from setuptools import find_packages, setup

package_name = 'loadcell_ui'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools', 'PyQt5', 'rclpy', 'std_msgs', 'python-qwt'],
    zip_safe=True,
    maintainer='Eungang',
    maintainer_email='m77956106@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
    'console_scripts': [
        'loadcell_monitor = loadcell_ui.loadcell_gui_node:main',
    ],
},

)
