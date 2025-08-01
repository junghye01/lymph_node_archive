import pandas as pd
import os
import SimpleITK as sitk

def load_confirmed_list(before_file_name,latest_file_name, sheet_name='LN_labeling'):
    before_df = pd.read_excel(before_file_name, sheet_name=sheet_name)
    latest_df=pd.read_excel(latest_file_name, sheet_name=sheet_name)

    latest_finished_df=latest_df[((latest_df['작업자 comment'].isnull()) & (latest_df['진행상태'] == '완료')) | (latest_df['Confirmed'] == "O")]
    latest_finished_List = sorted([f for f in list(latest_finished_df['No']) if f != 29])

    before_finished_df=before_df[((before_df['작업자 comment'].isnull()) & (before_df['진행상태'] == '완료')) | (before_df['Confirmed'] == "O")]
    before_finished_List = sorted([f for f in list(before_finished_df['No']) if f != 29])
    
    return latest_finished_List,before_finished_List

def get_dicom_dirs(data_path, confirmed_list):
    dicom_dirs = sorted([d for d in os.listdir(data_path) if int(d) in confirmed_list and d != '0029'])
    return dicom_dirs

def check_updates(before_finished_list,latest_finished_list,data_path,no_mask_file='./no_mask_file.txt'):
    assert len(before_finished_list)!=len(latest_finished_list),'No updated confirmed list'

    updated_list=[d for d in latest_finished_list if d not in before_finished_list]
    removed_list=[d for d in before_finished_list if d not in latest_finished_list]
    print(f'removed_list : {removed_list}')

    with open(no_mask_file,'r') as f:
        no_mask_list=f.readlines()
        no_mask_list=[int(line.strip()) for line in no_mask_list]
        no_mask_list=[d for d in no_mask_list if d not in removed_list]
    
    print(f'no_mask_list : {len(no_mask_list)}')
    updated_list=updated_list+no_mask_list

    updated_dirs=get_dicom_dirs(data_path,updated_list)
    print(f'updated_dirs : {len(updated_dirs)}')
    return updated_dirs

def dicom_to_nii_2d23d(dicom_dir, nii_file_path):
    reader = sitk.ImageSeriesReader()
    
    # # dicom file 불러오는 방식 변경
    dicom_files = reader.GetGDCMSeriesFileNames(dicom_dir)
    reader.SetFileNames(dicom_files)
    
    # DICOM 시리즈에서 3D 이미지 생성
    image3D = reader.Execute()
    
    # NIfTI 파일로 저장
    sitk.WriteImage(image3D, nii_file_path)
    print(f'Saved to {nii_file_path}')