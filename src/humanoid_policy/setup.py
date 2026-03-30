from setuptools import find_packages, setup


package_name = "humanoid_policy"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="Levente Horvath",
    maintainer_email="81264583+levente-horvath@users.noreply.github.com",
    description="ROS 2 runtime package for humanoid policy inference.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "policy_node = humanoid_policy.policy_node:main",
            "fixed_command_publisher = humanoid_policy.fixed_command_publisher:main",
        ],
    },
)
