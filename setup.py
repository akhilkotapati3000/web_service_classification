from setuptools import setup, find_packages
import os

# Read README for long description
with open("ssl_wsc/README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
def read_requirements():
    """Read requirements from requirements.txt"""
    with open("requirements.txt", "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name='ssl-wsc',
    version='1.0.0',
    author='SSL-WSC Development Team',
    author_email='research@ssl-wsc.org',
    description='Semi-Supervised Learning for Web Service Classification with Graph Neural Networks',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/ssl-wsc/ssl-wsc',
    packages=find_packages(),
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'Intended Audience :: Developers',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Software Development :: Libraries :: Python Modules',
    ],
    keywords='machine-learning semi-supervised-learning graph-neural-networks api-classification',
    python_requires='>=3.8',
    install_requires=read_requirements(),
    extras_require={
        'dev': [
            'pytest>=7.0.0',
            'pytest-cov>=4.0.0',
            'black>=22.0.0',
            'flake8>=5.0.0',
            'mypy>=1.0.0',
            'pre-commit>=3.0.0',
            'sphinx>=5.0.0',
        ],
        'gpu': [
            'torch>=2.0.0+cu118',
            'torch-geometric>=2.3.0',
        ],
    },
    entry_points={
        'console_scripts': [
            'ssl-wsc-train=ssl_wsc.train_pipeline:main',
            'ssl-wsc-predict=ssl_wsc.predict:main',
            'ssl-wsc-experiment=ssl_wsc.experimental_framework:main',
        ],
    },
    include_package_data=True,
    package_data={
        'ssl_wsc': ['artifacts/**/*', 'models/**/*'],
    },
    zip_safe=False,
    project_urls={
        'Bug Reports': 'https://github.com/ssl-wsc/ssl-wsc/issues',
        'Source': 'https://github.com/ssl-wsc/ssl-wsc',
        'Documentation': 'https://ssl-wsc.readthedocs.io/',
    },
)
