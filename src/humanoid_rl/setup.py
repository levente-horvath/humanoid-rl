from setuptools import find_packages, setup


package_name = "humanoid_rl"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    package_data={package_name: ["models/humanoid.xml"]},
    install_requires=[
        "gymnasium",
        "mujoco",
        "numpy",
        "stable-baselines3[extra]",
    ],
    python_requires=">=3.10",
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
            "perturbation_sweep = humanoid_rl.perturbation_sweep:main",
            "play_policy = humanoid_rl.play_policy:main",
        ],
    },
)
