import os
import random
import shutil
import SimpleITK as sitk
import pandas as pd
from tqdm import tqdm
import argparse
from utils import *
import nibabel as nib
import sys

no_mask_list='./no_mask_file.txt'
original_data_dir='/mnt/nas41/Chest/LeeSangMin_B/2024_LN_segmentation/Data_anony'

def dicom_to_nifti_conversion(updated_dirs, data_path):
    for dicom_dir in tqdm(updated_dirs):
        dicom_dir_path = os.path.join(data_path, dicom_dir)
        try:
            data_dir = next(sub_dir for sub_dir in os.listdir(dicom_dir_path) if sub_dir != 'Mask')
        except StopIteration:
            print(f"Warning: No valid subdirectory found in {dicom_dir_path}. Skipping.")
            continue
        data_dir_path = os.path.join(dicom_dir_path, data_dir)
        nii_file_path = os.path.join(data_dir_path, f'{data_dir}.nii.gz')
        dicom_to_nii_2d23d(data_dir_path, nii_file_path)


def convert_mask_to_nifti(updated_dirs, data_path):
    with open(no_mask_list, 'w') as f:
        f.truncate()  # 파일 초기화
        for dicom_dir in tqdm(updated_dirs, desc='Processing directories'):
            dicom_dir_path = os.path.join(data_path, dicom_dir)
            mask_dir_path = os.path.join(dicom_dir_path, 'Mask')

            # 디렉토리 생성 (Mask 폴더가 없을 경우)
            os.makedirs(mask_dir_path, exist_ok=True)

            copied_mask_file_path = None

            mask_file_path = os.path.join(original_data_dir, dicom_dir, 'Mask', 'MASK.hdr')
            mask_file_path2 = os.path.join(original_data_dir, dicom_dir, 'Mask', 'Mask.hdr')
            

            # 첫 번째 경로에 있는 파일이 있으면 복사
            if os.path.exists(mask_file_path):
                copied_mask_file_path = os.path.join(mask_dir_path, 'MASK.hdr')
                shutil.copy(mask_file_path, copied_mask_file_path)
                mask_image_path=mask_file_path.replace('.hdr','.img')
                shutil.copy(mask_image_path,copied_mask_file_path.replace('.hdr','.img'))
            # 두 번째 경로에 있는 파일이 있으면 복사
            elif os.path.exists(mask_file_path2):
                copied_mask_file_path = os.path.join(mask_dir_path, 'Mask.hdr')
                shutil.copy(mask_file_path2, copied_mask_file_path)
                mask_image_path=mask_file_path2.replace('.hdr','.img')
                shutil.copy(mask_image_path,copied_mask_file_path.replace('.hdr','.img'))
            # 파일이 없는 경우 처리
            else:
                print(f'Mask file not found for {dicom_dir}. Skipping.')
                f.write(dicom_dir + '\n')
                continue  # 파일이 없는 경우 다음 디렉토리로 넘어감

            # Mask 파일을 NIfTI로 변환
            output_path = os.path.join(mask_dir_path, 'MASK.nii.gz')
            try:
                image = sitk.ReadImage(copied_mask_file_path)
               
                sitk.WriteImage(image, output_path)
            except Exception as e:
                try:
                    image=nib.load(copied_mask_file_path)
                    image_data=image.get_fdata()
                    affine=image.affine
                    nifti_image=nib.Nifti1Image(image_data,affine)
                    nib.save(nifti_image,output_path)
                except:
                    print(f"Error reading mask in {dicom_dir}: {e}")
                    f.write(dicom_dir + '\n')
                    continue
            
            
def create_output_directories(paths):
    for k, i in paths.items():
        os.makedirs(i, exist_ok=True)
        print(f'{k} folder generated')

def split_train_test(updated_dirs, train_ratio=0.9, seed=12345):
    random.seed(seed)
    random.shuffle(updated_dirs)
    split_idx = int(len(updated_dirs) * train_ratio)
    train_dirs, test_dirs = updated_dirs[:split_idx], updated_dirs[split_idx:]
    print(f'total : {len(updated_dirs)}, train: {len(train_dirs)}, test: {len(test_dirs)}')
    return train_dirs, test_dirs

def copy_files(dirs, image_dest, label_dest, data_path):
    start=len(os.listdir(image_dest))+1
    
    print(f'start num : {start}')
    
    for i, dir_name in enumerate(tqdm(dirs, desc=f'Copying files to {image_dest}')):
        dir_path = os.path.join(data_path, dir_name)
        data_dir_path = os.path.join(dir_path, next(d for d in os.listdir(dir_path) if d != 'Mask'))
        mask_dir_path = os.path.join(dir_path, 'Mask')

        image_file = next(f for f in os.listdir(data_dir_path) if f.endswith('.nii.gz'))
        mask_file = 'MASK.nii.gz'

        image_path = os.path.join(data_dir_path, image_file)
        mask_path = os.path.join(mask_dir_path, mask_file)

        final_image_name = f'{start}_{os.path.basename(image_file[:-7])}_0000.nii.gz'
        final_mask_name = f'{start}_{os.path.basename(image_file[:-7])}_MASK.nii.gz'
        
        print(f'final_image_name : {final_image_name}, final_mask_name: {final_mask_name}')
        
        try:
            shutil.copy(image_path, os.path.join(image_dest, final_image_name))
            shutil.copy(mask_path, os.path.join(label_dest, final_mask_name))
            start += 1
        except Exception as e:
            print(f'Error copying files for {dir_name}: {e}')
        

def main():
    # File paths and directories
    parser=argparse.ArgumentParser(description='check_updates_and_convert')
    parser.add_argument('--images_Tr_path',type=str,default='./dataset/lymph_node/raw_data_latest2/imagesTr')
    parser.add_argument('--images_Ts_path',type=str,default='./dataset/lymph_node/raw_data_latest2/imagesTs')
    parser.add_argument('--data_path',type=str,default='../original_data/leesangmin_B/2024LN/Data_anony')
    parser.add_argument('--before_file_name',type=str,default='../original_data/leesangmin_B/2024LN/LN_labeling_20241016.xlsx')
    parser.add_argument('--latest_file_name',type=str,default='../original_data/leesangmin_B/2024LN/LN_labeling_20241105.xlsx')
    args=parser.parse_args()
    
    # Load confirmed list
    latest_finished_list,before_finished_list=load_confirmed_list(args.before_file_name, args.latest_file_name)

    print(f'# of latest : {len(latest_finished_list)}, # of before : {len(before_finished_list)}')

    # Check for updates
    updated_dirs = check_updates(before_finished_list,latest_finished_list,args.data_path)
    print(f'# of updated :{len(updated_dirs)}')

    sys.exit()
    
    if not updated_dirs:
        return

    # Convert DICOM to Nifti
    dicom_to_nifti_conversion(updated_dirs, args.data_path)

    # Convert mask.hdr to Nifti
    convert_mask_to_nifti(updated_dirs, args.data_path)

    with open(no_mask_list,'r') as file:
        for line in file:
            updated_dirs.remove(line.strip())
            
    print(f'updated dirs except no mask : {len(updated_dirs)}')

    # Create output directories
    paths = {
        'imagesTr_path': args.images_Tr_path,
        'LabelsTr_path': args.images_Tr_path.replace('imagesTr','LabelsTr'),
        'imagesTs_path': args.images_Ts_path,
        'LabelsTs_path': args.images_Ts_path.replace('imagesTs','LabelsTs'),
    }
    create_output_directories(paths)

    print(f'LabelsTr : {paths["LabelsTr_path"]}, LabelsTs : {paths["LabelsTs_path"]}')

    # Train/Test split
    train_dirs, test_dirs = split_train_test(updated_dirs)

    # Copy files
    copy_files(train_dirs, paths['imagesTr_path'], paths['LabelsTr_path'], args.data_path)
    copy_files(test_dirs, paths['imagesTs_path'], paths['LabelsTs_path'], args.data_path)

    print('Files copied successfully')

if __name__ == "__main__":
    main()
