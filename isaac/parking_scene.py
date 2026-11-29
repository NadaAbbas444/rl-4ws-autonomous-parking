"""Isaac Sim parking scene for the 4WS robot, bridged to ROS 2.

Run inside the Isaac Sim container (see docker/compose.yaml):

    /isaac-sim/python.sh /workspace/isaac/parking_scene.py --seed 3 --family lot

What it does
------------
1. Generates a parking layout with ``fws_rl.layouts`` (the same generator the
   policy was trained on) and writes it to ``runtime/layout.json`` for the ROS side.
2. Builds the scene: textured asphalt (VIO needs texture), slot markings,
   parked-car boxes, curb and walls.
3. Imports ``isaac/assets/fws_robot.urdf`` (generate with ``make urdf``) and sets the
   steering joints to position drives and the wheel joints to velocity drives.
4. Adds a stereo camera pair (D455 geometry: 95 mm baseline, 640x480 at 30 Hz,
   87 deg HFOV), an IMU on the physics step (200 Hz) and a 360 deg 2D lidar.
5. Builds the ROS 2 OmniGraph:
     pub  /clock, /joint_states, /scan,
          /camera/left/image_raw, /camera/right/image_raw (+ camera_info), /camera/imu
     sub  /joint_command_steer (JointState.position), /joint_command_wheel (JointState.velocity)

Written against the Isaac Sim 5.0 Python API (``isaacsim.*`` extension names).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "rl"))

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--family", choices=["street", "lot"], default=None)
parser.add_argument("--gap-factor", type=float, default=None)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--urdf", default=str(REPO / "isaac/assets/fws_robot.urdf"))
parser.add_argument("--layout-out", default=str(REPO / "runtime/layout.json"))
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

import numpy as np  # noqa: E402
import omni.graph.core as og  # noqa: E402
import omni.kit.commands  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.objects import FixedCuboid  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

enable_extension("isaacsim.ros2.bridge")
enable_extension("isaacsim.asset.importer.urdf")
enable_extension("isaacsim.sensors.physx")
enable_extension("isaacsim.sensors.physics")
simulation_app.update()

from fws_rl.config_io import default_vehicle  # noqa: E402
from fws_rl.layouts import generate_layout, sample_start  # noqa: E402

# ---------------------------------------------------------------- parameters
PHYSICS_HZ, RENDER_HZ = 200.0, 30.0
CAM_W, CAM_H, CAM_HFOV_DEG, BASELINE = 640, 480, 87.0, 0.095
H_APERTURE = 20.955  # mm
FOCAL = (CAM_W / (2 * math.tan(math.radians(CAM_HFOV_DEG) / 2))) * H_APERTURE / CAM_W  # mm
STEER_DRIVE = dict(stiffness=400.0, damping=20.0, max_force=15.0)  # tune in sim
WHEEL_DRIVE = dict(stiffness=0.0, damping=2.0, max_force=2.0)
ROBOT_PATH = "/World/fws_robot"

p = default_vehicle()
rng = np.random.default_rng(args.seed)
layout = generate_layout(rng, p, family=args.family, gap_factor=args.gap_factor)
start = sample_start(rng, layout, p, difficulty=1.0)
Path(args.layout_out).parent.mkdir(parents=True, exist_ok=True)
Path(args.layout_out).write_text(json.dumps({"seed": args.seed, "start": start, **layout.to_dict()}, indent=2))
print(f"[scene] layout={layout.family} gap={layout.gap:.3f} goals={[g.kind for g in layout.goals]} start={start}")

world = World(stage_units_in_meters=1.0, physics_dt=1.0 / PHYSICS_HZ, rendering_dt=1.0 / RENDER_HZ)
stage = omni.usd.get_context().get_stage()


# ---------------------------------------------------------------- ground with texture
def make_asphalt_texture(path: Path, size: int = 1024) -> Path:
    """Procedural asphalt (multi-scale noise + speckles) so ORB features exist everywhere."""
    from PIL import Image

    r = np.random.default_rng(1234)
    img = np.zeros((size, size))
    for scale, amp in ((4, 0.35), (16, 0.25), (64, 0.2), (256, 0.2)):
        small = r.random((scale, scale))
        img += amp * np.kron(small, np.ones((size // scale, size // scale)))
    img = 0.25 + 0.35 * (img - img.min()) / (np.ptp(img) + 1e-9)
    speck = r.random((size, size)) < 0.02
    img[speck] = r.uniform(0.6, 0.95, speck.sum())
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((img * 255).astype(np.uint8)).convert("RGB").save(path)
    return path


def textured_ground(half: float, tex: Path, tiles: float):
    mesh = UsdGeom.Mesh.Define(stage, "/World/Ground")
    mesh.CreatePointsAttr([(-half, -half, 0), (half, -half, 0), (half, half, 0), (-half, half, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set([(0, 0), (tiles, 0), (tiles, tiles), (0, tiles)])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())

    mat = UsdShade.Material.Define(stage, "/World/Looks/Asphalt")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/Asphalt/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    reader = UsdShade.Shader.Define(stage, "/World/Looks/Asphalt/st")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    texs = UsdShade.Shader.Define(stage, "/World/Looks/Asphalt/tex")
    texs.CreateIdAttr("UsdUVTexture")
    texs.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(tex))
    texs.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    texs.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    texs.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texs.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    # physics material on the ground
    pm = UsdShade.Material.Define(stage, "/World/Looks/GroundPhysics")
    pmapi = UsdPhysics.MaterialAPI.Apply(pm.GetPrim())
    pmapi.CreateStaticFrictionAttr(1.0)
    pmapi.CreateDynamicFrictionAttr(0.9)
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(pm, UsdShade.Tokens.weakerThanDescendants, "physics")


tex = make_asphalt_texture(REPO / "runtime/textures/asphalt.png")
extent = max(abs(layout.x_limits[0]), layout.lane_y[1]) + 1.0
textured_ground(extent, tex, tiles=extent * 2 / 0.5)  # one texture tile per 0.5 m

# light
omni.kit.commands.execute("CreatePrim", prim_type="DistantLight", prim_path="/World/Sun",
                          attributes={"inputs:intensity": 3000.0, "inputs:angle": 1.0})

# ---------------------------------------------------------------- obstacles + markings
palette = [(0.7, 0.1, 0.1), (0.1, 0.3, 0.7), (0.85, 0.85, 0.85), (0.15, 0.15, 0.15), (0.8, 0.6, 0.1)]
for i, o in enumerate(layout.obstacles):
    h = 0.14 if o.kind == "car" else (0.03 if o.kind == "curb" else 0.25)
    col = palette[i % len(palette)] if o.kind == "car" else (0.5, 0.5, 0.5)
    q = Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(o.yaw)).GetQuat()
    FixedCuboid(
        prim_path=f"/World/Obstacles/{o.kind}_{i}",
        position=np.array([o.x, o.y, h / 2]),
        orientation=np.array([q.GetReal(), *q.GetImaginary()]),
        scale=np.array([o.length, o.width, h]),
        color=np.array(col),
    )
xmin, xmax, ymin, ymax = layout.region
for j, (x0, y0, x1, y1) in enumerate([(xmin, ymin, xmin, ymax), (xmax, ymin, xmax, ymax)]):
    FixedCuboid(prim_path=f"/World/Markings/line_{j}", position=np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.0005]),
                scale=np.array([0.01, ymax - ymin, 0.001]), color=np.array([0.95, 0.95, 0.95]))
# collision off for paint
for j in range(2):
    prim = stage.GetPrimAtPath(f"/World/Markings/line_{j}")
    if prim and prim.HasAPI(UsdPhysics.CollisionAPI):
        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)

# ---------------------------------------------------------------- robot
if not Path(args.urdf).exists():
    raise SystemExit(f"{args.urdf} not found - run `make urdf` first")
_, import_cfg = omni.kit.commands.execute("URDFCreateImportConfig")
import_cfg.merge_fixed_joints = False
import_cfg.fix_base = False
import_cfg.make_default_prim = False
import_cfg.create_physics_scene = False
import_cfg.import_inertia_tensor = True
import_cfg.distance_scale = 1.0
_, robot_prim_path = omni.kit.commands.execute(
    "URDFParseAndImportFile", urdf_path=args.urdf, import_config=import_cfg,
    dest_path="", get_articulation_root=False,
)
# move the imported robot under ROBOT_PATH if the importer chose another location
if robot_prim_path != ROBOT_PATH and stage.GetPrimAtPath(robot_prim_path):
    omni.kit.commands.execute("MovePrim", path_from=robot_prim_path, path_to=ROBOT_PATH)


def find_prim(suffix: str):
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith(ROBOT_PATH) and str(prim.GetPath()).endswith("/" + suffix):
            return prim
    raise RuntimeError(f"prim */{suffix} not found under {ROBOT_PATH}")


def set_drive(joint_suffix: str, stiffness: float, damping: float, max_force: float):
    prim = find_prim(joint_suffix)
    drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(stiffness)
    drive.CreateDampingAttr(damping)
    drive.CreateMaxForceAttr(max_force)


CORNERS = ("front_left", "front_right", "rear_left", "rear_right")
STEER_JOINTS = [f"{c}_steer_joint" for c in CORNERS]
WHEEL_JOINTS = [f"{c}_wheel_joint" for c in CORNERS]
for j in STEER_JOINTS:
    set_drive(j, **STEER_DRIVE)
for j in WHEEL_JOINTS:
    set_drive(j, **WHEEL_DRIVE)

xf = UsdGeom.Xformable(stage.GetPrimAtPath(ROBOT_PATH))
xf.ClearXformOpOrder()
xf.AddTranslateOp().Set(Gf.Vec3d(start[0], start[1], 0.01))
xf.AddRotateZOp().Set(math.degrees(start[2]))

# ---------------------------------------------------------------- sensors
cam_link = str(find_prim("camera_link").GetPath())
# USD cameras look along -Z with +Y up; rotate so they look along the link's +X with +Z up.
CAM_ROT = Gf.Matrix3d(0, -1, 0, 0, 0, 1, -1, 0, 0)  # rows = camera x, y, z axes in link frame


def make_camera(name: str, y: float) -> str:
    path = f"{cam_link}/{name}"
    cam = UsdGeom.Camera.Define(stage, path)
    m = Gf.Matrix4d(1.0)
    m.SetRotateOnly(CAM_ROT)
    m.SetTranslateOnly(Gf.Vec3d(0, y, 0))
    cam.AddTransformOp().Set(m)
    cam.CreateFocalLengthAttr(FOCAL)
    cam.CreateHorizontalApertureAttr(H_APERTURE)
    cam.CreateVerticalApertureAttr(H_APERTURE * CAM_H / CAM_W)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
    return path


left_cam = make_camera("left_camera", BASELINE / 2)
right_cam = make_camera("right_camera", -BASELINE / 2)

from isaacsim.sensors.physics import IMUSensor  # noqa: E402

imu_path = f"{cam_link}/imu_sensor"
IMUSensor(prim_path=imu_path, name="imu", frequency=int(PHYSICS_HZ))

lidar_link = str(find_prim("lidar_link").GetPath())
_, lidar_prim = omni.kit.commands.execute(
    "RangeSensorCreateLidar", path="/lidar", parent=lidar_link, min_range=0.05, max_range=4.0,
    draw_points=False, draw_lines=False, horizontal_fov=360.0, vertical_fov=1.0,
    horizontal_resolution=1.0, vertical_resolution=1.0, rotation_rate=0.0, high_lod=False,
    yaw_offset=0.0, enable_semantics=False,
)
lidar_path = f"{lidar_link}/lidar"

# ---------------------------------------------------------------- ROS 2 graphs
keys = og.Controller.Keys
art_root = ROBOT_PATH
for prim in stage.Traverse():
    if str(prim.GetPath()).startswith(ROBOT_PATH) and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        art_root = str(prim.GetPath())
        break

og.Controller.edit(
    {"graph_path": "/ROS_Render", "evaluator_name": "execution"},
    {
        keys.CREATE_NODES: [
            ("tick", "omni.graph.action.OnPlaybackTick"),
            ("ctx", "isaacsim.ros2.bridge.ROS2Context"),
            ("simtime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
            ("clock", "isaacsim.ros2.bridge.ROS2PublishClock"),
            ("joint_pub", "isaacsim.ros2.bridge.ROS2PublishJointState"),
            ("steer_sub", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
            ("wheel_sub", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
            ("steer_ctrl", "isaacsim.core.nodes.IsaacArticulationController"),
            ("wheel_ctrl", "isaacsim.core.nodes.IsaacArticulationController"),
            ("rp_left", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
            ("rp_right", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
            ("img_left", "isaacsim.ros2.bridge.ROS2CameraHelper"),
            ("img_right", "isaacsim.ros2.bridge.ROS2CameraHelper"),
            ("info_left", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
            ("info_right", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
            ("lidar_read", "isaacsim.sensors.physx.IsaacReadLidarBeams"),
            ("scan_pub", "isaacsim.ros2.bridge.ROS2PublishLaserScan"),
        ],
        keys.SET_VALUES: [
            ("joint_pub.inputs:targetPrim", [Sdf.Path(art_root)]),
            ("joint_pub.inputs:topicName", "joint_states"),
            ("steer_sub.inputs:topicName", "joint_command_steer"),
            ("wheel_sub.inputs:topicName", "joint_command_wheel"),
            ("steer_ctrl.inputs:targetPrim", [Sdf.Path(art_root)]),
            ("wheel_ctrl.inputs:targetPrim", [Sdf.Path(art_root)]),
            ("rp_left.inputs:cameraPrim", [Sdf.Path(left_cam)]),
            ("rp_right.inputs:cameraPrim", [Sdf.Path(right_cam)]),
            ("rp_left.inputs:width", CAM_W), ("rp_left.inputs:height", CAM_H),
            ("rp_right.inputs:width", CAM_W), ("rp_right.inputs:height", CAM_H),
            ("img_left.inputs:type", "rgb"), ("img_right.inputs:type", "rgb"),
            ("img_left.inputs:topicName", "camera/left/image_raw"),
            ("img_right.inputs:topicName", "camera/right/image_raw"),
            ("img_left.inputs:frameId", "camera_left_optical_frame"),
            ("img_right.inputs:frameId", "camera_right_optical_frame"),
            ("info_left.inputs:topicName", "camera/left/camera_info"),
            ("info_right.inputs:topicName", "camera/right/camera_info"),
            ("info_left.inputs:frameId", "camera_left_optical_frame"),
            ("info_right.inputs:frameId", "camera_right_optical_frame"),
            ("lidar_read.inputs:lidarPrim", [Sdf.Path(lidar_path)]),
            ("scan_pub.inputs:topicName", "scan"),
            ("scan_pub.inputs:frameId", "lidar_link"),
        ],
        keys.CONNECT: [
            ("tick.outputs:tick", "clock.inputs:execIn"),
            ("tick.outputs:tick", "joint_pub.inputs:execIn"),
            ("tick.outputs:tick", "steer_sub.inputs:execIn"),
            ("tick.outputs:tick", "wheel_sub.inputs:execIn"),
            ("tick.outputs:tick", "rp_left.inputs:execIn"),
            ("tick.outputs:tick", "rp_right.inputs:execIn"),
            ("tick.outputs:tick", "lidar_read.inputs:execIn"),
            ("ctx.outputs:context", "clock.inputs:context"),
            ("ctx.outputs:context", "joint_pub.inputs:context"),
            ("ctx.outputs:context", "steer_sub.inputs:context"),
            ("ctx.outputs:context", "wheel_sub.inputs:context"),
            ("ctx.outputs:context", "img_left.inputs:context"),
            ("ctx.outputs:context", "img_right.inputs:context"),
            ("ctx.outputs:context", "info_left.inputs:context"),
            ("ctx.outputs:context", "info_right.inputs:context"),
            ("ctx.outputs:context", "scan_pub.inputs:context"),
            ("simtime.outputs:simulationTime", "clock.inputs:timeStamp"),
            ("simtime.outputs:simulationTime", "joint_pub.inputs:timeStamp"),
            ("simtime.outputs:simulationTime", "scan_pub.inputs:timeStamp"),
            ("steer_sub.outputs:execOut", "steer_ctrl.inputs:execIn"),
            ("steer_sub.outputs:jointNames", "steer_ctrl.inputs:jointNames"),
            ("steer_sub.outputs:positionCommand", "steer_ctrl.inputs:positionCommand"),
            ("wheel_sub.outputs:execOut", "wheel_ctrl.inputs:execIn"),
            ("wheel_sub.outputs:jointNames", "wheel_ctrl.inputs:jointNames"),
            ("wheel_sub.outputs:velocityCommand", "wheel_ctrl.inputs:velocityCommand"),
            ("rp_left.outputs:execOut", "img_left.inputs:execIn"),
            ("rp_left.outputs:execOut", "info_left.inputs:execIn"),
            ("rp_left.outputs:renderProductPath", "img_left.inputs:renderProductPath"),
            ("rp_left.outputs:renderProductPath", "info_left.inputs:renderProductPath"),
            ("rp_right.outputs:execOut", "img_right.inputs:execIn"),
            ("rp_right.outputs:execOut", "info_right.inputs:execIn"),
            ("rp_right.outputs:renderProductPath", "img_right.inputs:renderProductPath"),
            ("rp_right.outputs:renderProductPath", "info_right.inputs:renderProductPath"),
            ("lidar_read.outputs:execOut", "scan_pub.inputs:execIn"),
            ("lidar_read.outputs:azimuthRange", "scan_pub.inputs:azimuthRange"),
            ("lidar_read.outputs:depthRange", "scan_pub.inputs:depthRange"),
            ("lidar_read.outputs:horizontalFov", "scan_pub.inputs:horizontalFov"),
            ("lidar_read.outputs:horizontalResolution", "scan_pub.inputs:horizontalResolution"),
            ("lidar_read.outputs:intensitiesData", "scan_pub.inputs:intensitiesData"),
            ("lidar_read.outputs:linearDepthData", "scan_pub.inputs:linearDepthData"),
            ("lidar_read.outputs:numCols", "scan_pub.inputs:numCols"),
            ("lidar_read.outputs:numRows", "scan_pub.inputs:numRows"),
            ("lidar_read.outputs:rotationRate", "scan_pub.inputs:rotationRate"),
        ],
    },
)

# IMU on every physics step (VIO wants >= 200 Hz, rendering runs at 30 Hz)
og.Controller.edit(
    {"graph_path": "/ROS_Physics", "evaluator_name": "execution"},
    {
        keys.CREATE_NODES: [
            ("phys", "isaacsim.core.nodes.OnPhysicsStep"),
            ("ctx", "isaacsim.ros2.bridge.ROS2Context"),
            ("simtime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
            ("imu_read", "isaacsim.sensors.physics.IsaacReadIMU"),
            ("imu_pub", "isaacsim.ros2.bridge.ROS2PublishImu"),
        ],
        keys.SET_VALUES: [
            ("imu_read.inputs:imuPrim", [Sdf.Path(imu_path)]),
            ("imu_read.inputs:readGravity", True),
            ("imu_pub.inputs:topicName", "camera/imu"),
            ("imu_pub.inputs:frameId", "camera_imu_frame"),
        ],
        keys.CONNECT: [
            ("phys.outputs:step", "imu_read.inputs:execIn"),
            ("imu_read.outputs:execOut", "imu_pub.inputs:execIn"),
            ("ctx.outputs:context", "imu_pub.inputs:context"),
            ("simtime.outputs:simulationTime", "imu_pub.inputs:timeStamp"),
            ("imu_read.outputs:angVel", "imu_pub.inputs:angularVelocity"),
            ("imu_read.outputs:linAcc", "imu_pub.inputs:linearAcceleration"),
            ("imu_read.outputs:orientation", "imu_pub.inputs:orientation"),
        ],
    },
)

# ---------------------------------------------------------------- run
world.reset()
world.play()
print("[scene] running - Ctrl+C to stop")
try:
    while simulation_app.is_running():
        world.step(render=True)
except KeyboardInterrupt:
    pass
simulation_app.close()
