import os
import glob
import sys
print(sys.path)
import pandas as pd
import pydicom
import SimpleITK as sitk
from multiprocessing import Pool
import threading
import time
from pypinyin import pinyin, lazy_pinyin, Style
import json
import pickle
import h5py
#00000
import docker
import time 

from tqdm import tqdm
from image_process import save_nifit


def run_docker_niftymic(id_file,
                        data_path = '/data/yunzhixu/Data/hydrocephalus/Tmp_Data/eT1W_FFE/',
                        moda = 'eT1W_FFE',
                        log_path = '/data/yunzhixu/Data/hydrocephalus/Tmp_Data/eT1W_FFE_SVR_900.txt'):
    nii_name_list = [name.split('/')[-1].split('.')[0] for name in id_file]
    nii_name_list = ['/home/data/'+name+'.nii.gz' for name in nii_name_list]
    id_name = id_file[0].split('/')[-1].split('__')[0]
    # print('nii_name_list',nii_name_list)
    # print('id_name',id_name)    
    save_path = '/SVR/'+id_name+'_'+moda+'_SVR.nii.gz'
    # local_path = '/data/yunzhixu/Data/hydrocephalus/Tmp_Data/eT1W_FFE/SVR/'+id_name+'_eT1W_FFE_SVR.nii.gz'
    local_path = data_path+'SVR/'+id_name+'_'+moda+'_SVR.nii.gz'
    ##判断是否已经存在
    if os.path.exists(local_path):
        print(id_name+' has been processed')
        with open(log_path,'a') as f:
            f.write(str(id_name)+' has been processed'+'\n')
    else:
        
        # data_path = '/data/yunzhixu/Data/hydrocephalus/Tmp_Data/eT1W_FFE/'
        print('id_name',id_name)
        print(nii_name_list)
        print(data_path)
        # os.system('docker run --rm --mount type=bind,source=%s,target=/home/data  docker.1ms.run/renbem/niftymic niftymic_reconstruct_volume  --filenames %s  --output /home/data%s'%(data_path, ' '.join(nii_name_list), save_path))
        ##使用docker库运行
        time0 = time.time()
        client = docker.from_env()
        container = client.containers.run(
                                        image="docker.1ms.run/renbem/niftymic:latest",  # 镜像名称
                                        command="niftymic_reconstruct_volume  --filenames %s  --output /home/data%s "%(' '.join(nii_name_list),save_path),  # 容器内执行的命令
                                        volumes={
                                            data_path: {"bind": "/home/data", "mode": "rw"}  # 挂载本地目录到容器的 /data 目录
                                        },
                                        detach=True,  # 后台运行
                                        )
        container.wait()
        ##停止并删除1
        container.stop()
        container.remove()
        spend_time = time.time()-time0
        with open(log_path,'a') as f:
            f.write(str(id_name)+' completed'+' spend_time:'+str(spend_time)+'\n')


def SVR_moda():
    '''
    用于不同模态测试
    '''
    root_path = '/data/yunzhixu/Data/hydrocephalus/Data_Tree/zju_chd_id_new/'
    ##遍历id文件夹
    id_files = glob.glob(root_path+'/*')
    print(id_files,len(id_files))
    id_name = [id.split('/')[-1] for id in id_files]
    moda_name = ['eT1W_FFE+C']
    ##遍历模态
    for id_file in id_files:
        id_name = id_file.split('/')[-1]
        file = glob.glob(id_file+'/*.nii.gz')
        nii_name = [name.split('/')[-1] for name in file]
        moda_names = [name.split('.')[0].split('__')[2] for name in nii_name]
        # print(moda_names)
        svr_list = []
        for i in range(len(moda_names)):
            if moda_names[i] in moda_name:
                svr_list.append(file[i])
        
        svr_list = sorted(svr_list)
        # print(id_name,svr_list)
        # print(id_name,svr_list)
        if len(svr_list) <=1:
            continue
        else:
            print(id_name,svr_list)
            run_docker_niftymic(svr_list,data_path = id_file+'/',moda = 'eT1W_FFE+C',log_path = '/data/yunzhixu/Data/hydrocephalus/Tmp_Data/eT1W_FFE+C.txt')
        ##进行合并


def svr_seg():
    '''
    对SVR的图像使用seg全脑分割：
    '''



    root_path = '/data/yunzhixu/Data/hydrocephalus/Tmp_Data/eT1W_FFE/SVR'
    ##遍历后缀为nii.gz的文件
    nii_files = glob.glob(root_path+'/*.nii.gz')
    print(nii_files,len(nii_files))
    print(len(nii_files))
    ##排除以_mask结尾的文件
    nii_files = [file for file in nii_files if not file.endswith('_mask.nii.gz')]
    # print(nii_files,len(nii_files))
    # print(len(nii_files))
    seg_path ='/data/yunzhixu/Data/hydrocephalus/Tmp_Data/eT1W_FFE/SVR_SEG'


    ##对采样的数据进行处理：
  
    # sample_path = '/data/yunzhixu/Data/hydrocephalus/Tmp_Data/eT1W_FFE/SVR_sample'
    # # nii_files = [sample_path+'/'+id[0]+'_eT1W_FFE_SVR.nii.gz' for id in sample_id]
    # nii_files = glob.glob(sample_path+'/*.nii.gz')
    # print(nii_files)



    for nii_file in nii_files[::]:
        #判断文件是否已经存在
        # print(seg_path+'/'+nii_file.split('/')[-1])
        if os.path.exists(seg_path+'/'+nii_file.split('/')[-1].split('.')[0]+'_synthseg.nii.gz'):
            with open('/data/yunzhixu/Data/hydrocephalus/Tmp_Data/eT1W_FFE_SVR_inverse_SEG.txt','a') as f:
                f.write(str(nii_file.split('/')[-1])+' has been processed'+'\n')
        else:
            os.system('python3 /home/yunzhixu/project/hydrocephalus/SynthSeg/scripts/commands/SynthSeg_predict.py --i %s --o %s --threads 4'%(nii_file,seg_path))
            with open('/data/yunzhixu/Data/hydrocephalus/Tmp_Data/eT1W_FFE_SVR_inverse_SEG.txt','a') as f:
                f.write(str(nii_file.split('/')[-1])+' has been seg'+'\n')