import os
from pkg_resources import get_distribution
import torch
import csv
import zipfile
"""文件夹及其路径管理"""


def get_installed_location():
    """
    获取根目录路径
    :return: 根目录路径
    """
    installed_location = get_distribution('fusion').location
    return installed_location


def find_folder(env_name, alg_name, history_length, folder_idx):
    """
    寻找run文件夹中的指定文件
    :param env_name: 环境名称
    :param alg_name: 算法名称
    :param folder_type: max代表找到当前最大的该种文件,next代表直接创建下一个序号的
    :return:找到的文件夹路径
    """
    installed_location = get_installed_location()
    run_dir = os.path.join(installed_location, 'run', env_name, alg_name, f"{history_length}")

    if not os.path.exists(run_dir):
        os.makedirs(run_dir)

    folder_suffixes = []
    for folder_name in os.listdir(run_dir):
        if folder_name.isdigit():
            folder_suffixes.append(int(folder_name))

    dir_path = os.path.join(run_dir, f"{folder_idx}")

    if folder_idx not in folder_suffixes:
        make_new_dir(dir_path)
        is_new_dir = True
    else:
        is_new_dir = False

    return dir_path, is_new_dir


def make_new_dir(dir_path):
    current_directory = os.getcwd()

    os.mkdir(dir_path)
    os.mkdir(os.path.join(dir_path, 'para'))
    os.mkdir(os.path.join(dir_path, 'data'))
    os.mkdir(os.path.join(dir_path, 'save_buffer'))

    with open(os.path.join(dir_path, 'reward_raw.csv'), 'w', newline='') as csvfile:
        pass

    with open(os.path.join(dir_path, 'reward.csv'), 'w', newline='') as csvfile:
        pass
    
    # return  

    # 保存代码
    # archive_path = os.path.join(dir_path, 'code.zip')
    # archive = zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED)
    
    # MYLOG(f"开始压缩{current_directory}")
    # # 遍历当前目录下的所有文件和文件夹
    # for root, dirs, files in os.walk(current_directory):
    #     for file in files:
    #         file_path = os.path.join(root, file)

    #         need_save = True
    #         for except_name in ['run', 'buffer.mat', '.avi', '.onnx', 'save_data', 'glibc', 'experiment_result', "+"]:
    #             if except_name in file_path:
    #                 need_save = False
    #                 break

    #         if need_save:
    #             try:
    #                 archive.write(file_path, os.path.relpath(file_path, current_directory))
    #             except:
    #                 MYLOG(f"{file_path}保存失败")

    # 关闭压缩包
    # archive.close()

def MYLOG(string='', renew=False):
    if renew:
        t = 'w'
    else:
        t = 'a'

    with open(os.path.join(get_installed_location(), 'myout.txt'), t, encoding='utf-8') as f:
        f.write(string)
        f.write('\n')
