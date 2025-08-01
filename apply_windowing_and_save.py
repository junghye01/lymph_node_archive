import os
import SimpleITK as sitk
from tqdm import tqdm
import argparse
import numpy as np


def apply_windowing(image_array, window_level, window_width):
    """
    Apply windowing to a CT image.

    Parameters:
    - image_array: The input CT image as a numpy array.
    - window_level: The window level (center).
    - window_width: The window width.

    Returns:
    - The windowed image as a numpy array.
    """
    
    # Calculate windowing parameters
    min_value = window_level - (window_width / 2) # window의 chlwjrkqt
    max_value = window_level + (window_width / 2) # window의 최고값
    
    # Apply windowing
    windowed_image = np.clip(image_array, min_value, max_value) # 이미지 배열의 값을 min_value와 max_value
    
    # Normalize to [0, 1] for visualization
    windowed_image = (windowed_image - min_value) / (max_value - min_value)
    
    return windowed_image

def save_as_nifti(image_array, reference_image, output_path):
    """
    Save a numpy array as a NIfTI file using the reference image's metadata.

    Parameters:
    - image_array: The image data as a numpy array.
    - reference_image: A SimpleITK image to use as a reference for metadata.
    - output_path: The path where the output NIfTI file will be saved.
    """
    # Convert the numpy array back to a SimpleITK image
    sitk_image = sitk.GetImageFromArray(image_array)
    
    # Copy the metadata from the reference image
    sitk_image.SetSpacing(reference_image.GetSpacing())
    sitk_image.SetOrigin(reference_image.GetOrigin())
    sitk_image.SetDirection(reference_image.GetDirection())
    
    # Save the image as a NIfTI file
    sitk.WriteImage(sitk_image, output_path)
    print(f"Saved windowed image to {output_path}")

def apply_windowing_and_save(image_dir,version='v3',window_level=35,window_width=350):
    
    flag=os.path.basename(image_dir)
    for file_name in tqdm(os.listdir(image_dir),desc=f'{flag} windowing starts'):
        if file_name.startswith('volume'):
            continue
        
        nii_file_path=os.path.join(image_dir,file_name)
        
        ct_image=sitk.ReadImage(nii_file_path)
        ct_array=sitk.GetArrayFromImage(ct_image)
        windowed_image=apply_windowing(ct_array,window_level,window_width)
        output_dir=f'{image_dir}_{version}'

        os.makedirs(output_dir,exist_ok=True)
        output_path=os.path.join(output_dir,file_name)
    
        save_as_nifti(windowed_image,ct_image,output_path)

def main():
    parser=argparse.ArgumentParser(description='Apply windowing')
    parser.add_argument('--data_dir',type=str,default='./U-Mamba/data/nnUNet_raw/Dataset718_new_testdata')
    parser.add_argument('--version',type=str,default='v2')
    args=parser.parse_args()

    # train
    #imagesTr_path=os.path.join(args.data_dir,'imagesTr')
    #apply_windowing_and_save(imagesTr_path,args.version)

    # test
    imagesTs_path=os.path.join(args.data_dir,'imagesTs')
    apply_windowing_and_save(imagesTs_path,args.version)


    
if __name__=='__main__':
    main()