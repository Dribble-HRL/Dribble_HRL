from setuptools import find_packages
from distutils.core import setup

setup(
    name='dribble-hrl',
    version='1.0.0',
    license="BSD-3-Clause",
    packages=find_packages(),
    install_requires=[
                      'params-proto==2.10.9',
                      'gym==0.26.0',
                      'tqdm',
                      'matplotlib',
                      'numpy==1.23.5',
                      'wandb[media]',  # 'wandb==0.15.0',
                      'moviepy',
                      'pdbpp',
                      'tensorboard',
                      # 'imageio'
                      ]
)
