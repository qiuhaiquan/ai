from setuptools import setup, find_packages

setup(
    name='ai_neural_network',  # 建议使用小写字母+下划线的规范命名
    version='1.0.0',
    packages=find_packages(where='src'),  # 从src目录查找包
    package_dir={'': 'src'},  # 指定包的根目录为src
    url='https://github.com/yourusername/ai_neural_network',  # 补充项目仓库地址（可选）
    license='MIT',  # 补充开源协议（可选）
    author='仇海泉',
    author_email='1836244962@qq.com',
    description='一个包含CNN、RNN及注意力机制的神经网络框架',
    install_requires=[  # 补充项目依赖
        'numpy>=1.21.0',
    ],
    python_requires='>=3.8',  # 指定兼容的Python版本
)