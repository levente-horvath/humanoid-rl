from setuptools import find_packages, setup


package_name = "humanoid_rl"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/models", ["models/humanoid.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Levente Horvath",
    maintainer_email="81264583+levente-horvath@users.noreply.github.com",
    description="MuJoCo training environments and RL workflows.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "train = humanoid_rl.train:main",
            "train_ppo = humanoid_rl.train_ppo:main",
            "evaluate_policy = humanoid_rl.evaluate_policy:main",
            "evaluate_walking_baseline = humanoid_rl.evaluate_walking_baseline:main",
            "select_best_checkpoint = humanoid_rl.select_best_checkpoint:main",
            "plot_training_run = humanoid_rl.plot_training_run:main",
        ],
    },
)
