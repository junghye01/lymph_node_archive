import os
import numpy as np
import pandas as pd
import argparse
import SimpleITK as sitk
import scipy.ndimage
from scipy.spatial.distance import cdist
from tqdm import tqdm
from ast import literal_eval
from scipy.ndimage import label,generate_binary_structure, distance_transform_edt, binary_erosion
from collections import defaultdict

def load_nifti_sitk(nifti_path):
    """
    SimpleITK를 사용하여 NIfTI 파일을 NumPy 배열로 변환
    :param nifti_path: NIfTI 파일 경로
    :return: 3D NumPy 배열 (0과 1의 바이너리 마스크), SimpleITK 이미지 객체
    """
    sitk_image = sitk.ReadImage(nifti_path)
    array = sitk.GetArrayFromImage(sitk_image)
    return (array > 0).astype(np.uint8), sitk_image



def get_surface_distances(pred_mask, gt_mask, spacing=None, connectivity=1):
    """
    표면 점 간 거리 계산 (distance_transform_edt 사용)
    """
    pred_mask = np.atleast_1d(pred_mask.astype(bool))
    gt_mask = np.atleast_1d(gt_mask.astype(bool))

    # Spacing 정규화
    if spacing is not None:
        spacing = np.asarray(spacing, dtype=np.float64)

    # 표면 추출
    struct = generate_binary_structure(pred_mask.ndim, connectivity)
    pred_border = pred_mask ^ binary_erosion(pred_mask, structure=struct)
    gt_border = gt_mask ^ binary_erosion(gt_mask, structure=struct)

    # 빈 마스크 예외 처리
    if np.count_nonzero(pred_mask) == 0 or np.count_nonzero(gt_mask) == 0:
        return np.inf  # 예외 처리

    # 거리 변환 후 최근접 거리 계산
    dt = distance_transform_edt(~gt_border, sampling=spacing)
    surface_distances = dt[pred_border]
    
    return surface_distances

def hd95(pred_mask, gt_mask, spacing=None, connectivity=1):
    """
    HD95 계산 (distance_transform_edt 기반)
    """
    hd1 = get_surface_distances(pred_mask, gt_mask, spacing, connectivity)
    hd2 = get_surface_distances(gt_mask, pred_mask, spacing, connectivity)
    
    hd95_value = np.percentile(np.hstack((hd1, hd2)), 95)
    return hd95_value

def compute_dice_score(ref_component, pred_component):
    """
    Dice Score 계산
    :param ref_component: Ground Truth 마스크 (3D NumPy 배열)
    :param pred_component: 예측 마스크 (3D NumPy 배열)
    :return: Dice Score (float)
    """
    intersection = np.sum(ref_component & pred_component)
    gt_volume_sum = np.sum(ref_component)
    pred_volume_sum = np.sum(pred_component)

    if gt_volume_sum + pred_volume_sum == 0:
        return 1.0 if gt_volume_sum == pred_volume_sum else 0.0

    return (2.0 * intersection) / (gt_volume_sum + pred_volume_sum)

def compute_performance(threshold_range, ref_dir, pred_dir, matching_result):
    """
    특정 Short Axis Diameter 범위에서 Dice Score 및 HD95 계산
    :param threshold_range: (min, max) threshold 범위
    :param ref_dir: Ground Truth NIfTI 파일 디렉토리
    :param pred_dir: Prediction NIfTI 파일 디렉토리
    :param matching_result: GT와 Prediction 매칭 결과 데이터프레임
    :return: Dice Score 평균, HD95 평균, GT 총 개수, 매칭된 개수
    """

    min_th, max_th = threshold_range

    filter_query = f'Short_Axis_Length < {max_th} & Short_Axis_Length {" >" if min_th == 0 else ">="} {min_th}'
    matching_result_filtered = matching_result.query(filter_query)
    
    total_gt = len(matching_result_filtered)

    dice_list,sens_list,ppv_list=[],[],[]

    matched= 0

    for _, row in tqdm(matching_result_filtered.iterrows(), total=total_gt):
        file_name, gt_comp, pred_comp_list = row['FileName'], row['GT_Component'], row['Pred_Component']

        if not pred_comp_list or pd.isna(pred_comp_list):
            dice_list.append(0.0)
            sens_list.append(0.0)
            ppv_list.append(np.nan)
            continue
        
        pred_comp_list = literal_eval(pred_comp_list)
        ref_mask, ref_img = load_nifti_sitk(os.path.join(ref_dir, file_name))
        pred_mask, _ = load_nifti_sitk(os.path.join(pred_dir, file_name))

        ref_ccl, _ = label(ref_mask > 0)
        pred_ccl, _ = label(pred_mask > 0)

        spacing = np.array(ref_img.GetSpacing())[::-1]
        ref_component = ref_ccl == gt_comp
        pred_component = np.any([pred_ccl == pc for pc in pred_comp_list], axis=0)

        intersection = np.sum(ref_component & pred_component)
        fp=np.sum((~ref_component) & pred_component)
        fn=np.sum(ref_component & (~pred_component))

        if intersection > 0:
            matched += 1

        dice= compute_dice_score(ref_component, pred_component)
        #hd95_val=hd95(pred_component,ref_component,spacing,connectivity=1)

        dice_list.append(dice)
        
        sensitivity=intersection/(intersection+fn) if intersection+fn>0 else 0.0
        sens_list.append(sensitivity)

        ppv=intersection/(intersection+fp) if intersection+fp >0 else 0.0
        ppv_list.append(ppv)

        
    dice_mean=np.mean(dice_list)
    dice_std=np.std(dice_list)

    #hd95_mean=np.mean(hd95_list)
    #hd95_std=np.std(hd95_list)

    sens_mean=np.mean(sens_list)
    sens_std=np.std(sens_list)

    ppv_mean=np.nanmean(ppv_list)
    ppv_std=np.nanstd(ppv_list)

    detection_ratio=matched / total_gt

    return dice_mean, dice_std, total_gt, matched,sens_mean,sens_std,ppv_mean,ppv_std,detection_ratio,sens_list,ppv_list,dice_list


def evaluate_multiple_ranges(threshold_ranges,ref_dir,pred_dir,result_csv_path,output_csv_path,detect_df_path):
    matching_result=pd.read_csv(result_csv_path)
    result_dict=defaultdict(list)
    
    # boxplot
    boxplot_values = defaultdict(lambda: {'sensitivity': [], 'ppv': [], 'dice' : []})

    for threshold_range in tqdm(threshold_ranges):
        min_th, max_th = threshold_range

        threshold_key=f'{min_th}-{max_th}'
        dice_mean, dice_std, total_gt, matched, sens_mean,sens_std,ppv_mean,ppv_std,detection_ratio,sens_list,ppv_list,dice_list = compute_performance(
        threshold_range, ref_dir, pred_dir, matching_result
        )

        # save values to boxplot
        boxplot_values[threshold_key]['sensitivity']=sens_list
        boxplot_values[threshold_key]['ppv']=ppv_list
        boxplot_values[threshold_key]['dice']=dice_list

        print(f'{threshold_range} Dice Score: {dice_mean:.4f} ± {dice_std:.4f}, '
        f'Sensitivity: {sens_mean:.4f} ± {sens_std:.4f}, '
        f'PPV: {ppv_mean:.4f} ± {ppv_std:.4f}, '
        f'# of GT: {total_gt}, # of Matched: {matched}, '
        f'Detection Ratio: {detection_ratio:.4f}')

        result_dict['threshold_range'].append(str(threshold_range))
        result_dict['Dice_Score'].append(f'{dice_mean:.4f} ± {dice_std:.4f}')
        result_dict['Total_GT'].append(total_gt)
        result_dict['Matched'].append(matched)
        result_dict['Sensitivity'].append(f'{sens_mean:.4f} ± {sens_std:.4f}')
        result_dict['PPV'].append(f'{ppv_mean:.4f} ± {ppv_std:.4f}')
        result_dict['Detection_ratio'].append(f'{detection_ratio:.4f}')
    
    # save boxplot
    all_records = []
    for bin_name, metric_dict in boxplot_values.items():
        all_records.append({'LengthBin': bin_name, 'metrics': 'Sensitivity', 'val_list': metric_dict['sensitivity'] })
        all_records.append({'LengthBin': bin_name, 'metrics': 'PPV', 'val_list': metric_dict['ppv'] })
        all_records.append({'LengthBin': bin_name, 'metrics': 'Dice', 'val_list': metric_dict['dice'] })
        
    
    df_boxplot=pd.DataFrame(all_records)
    df_boxplot['val_list']=df_boxplot['val_list'].apply(str)
    df_boxplot.to_csv(detect_df_path,index=False)

    output_df = pd.DataFrame(result_dict, columns=[
        'threshold_range', 'Dice_Score', 
        'Total_GT', 'Matched', 'Sensitivity', 'PPV', 'Detection_ratio'
    ])
    output_df.to_csv(output_csv_path, index=False)
            

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--threshold_ranges', type=str, default='[(0,float("inf")),(0,6),(6,8),(8,10),(6,10),(10,15),(6,float("inf")),(8,float("inf")),(10,float("inf")),(15,float("inf"))]')
    parser.add_argument('--ref_dir', type=str, default='./U-Mamba/data/nnUNet_raw/Dataset713_Lymph_Node_82/labelsTs_edited')
    parser.add_argument('--pred_dir', type=str, default='./U-Mamba/data/nnUNet_results/Dataset713_Lymph_Node_82/nnUNetTrainerUMambaBot__nnUNetPlans__3d_fullres/fold_0_1_2_3_4_predictions_edited/postprocessed')
    parser.add_argument('--result', type=str, default='./U-Mamba/data/nnUNet_results/Dataset713_Lymph_Node_82/matching_results_edited.csv')
    parser.add_argument('--output', type=str, default='./U-Mamba/data/nnUNet_results/Dataset713_Lymph_Node_82/detect_seg_results.csv')
    parser.add_argument('--detect_df', type=str, default='./U-Mamba/data/nnUNet_results/Dataset713_Lymph_Node_82/sensitivity_ppv_boxplot_values.csv')
    
    args = parser.parse_args()

    try:
        threshold_ranges=literal_eval(args.threshold_ranges)
    except (ValueError,SyntaxError):
        threshold_ranges=eval(args.threshold_ranges)

    evaluate_multiple_ranges(threshold_ranges,args.ref_dir,args.pred_dir,args.result,args.output,args.detect_df)
    