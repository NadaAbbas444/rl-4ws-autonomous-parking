from setuptools import setup

package_name = "fws_control"
setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="4WS double-Ackermann controller and wheel odometry",
    license="Apache-2.0",
    entry_points={"console_scripts": ["fws_controller = fws_control.controller_node:main"]},
)
