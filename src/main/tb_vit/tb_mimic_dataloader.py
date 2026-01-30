import os
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms
import pandas as pd

#-------------------------------------------------------------------------------- 

MIMICcolumns = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Enlarged Cardiomediastinum', 'Fracture',
                'Lung Lesion', 'Lung Opacity', 'No Finding', 'Pleural Effusion', 'Pleural Other', 'Pneumonia',
                'Pneumothorax', 'Support Devices', 'Tuberculosis']


class TBMimicDataset(Dataset):
    
    #-------------------------------------------------------------------------------- 
    def __init__(self, columns=None, split="train", img_size=(512, 512)):
        self.bellarus_root = "/data/mariammaa/tb_tmlr/dataset/bellarus/"
        self.montegomery_root = "/data/mariammaa/tb_tmlr/dataset/montegomery/"
        self.tbx11k_root = "/data/mariammaa/tb_tmlr/dataset/tbx11k_hr/"
        self.vindr_root = "/data/mariammaa/tb_tmlr/dataset/vindr/"
        self.mimic_root = "/data/mariammaa/mimic_cxr/"
        if columns != None:
            self.columns = columns
        else:
            self.columns = MIMICcolumns                

        self.listImagePaths = []
        self.listImageLabels = []

        self.transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])  
        
        self.get_bellarus(split=split)
        self.get_montegomery(split)
        self.get_tbx11k(split=split)
        self.get_vindr(split=split)
        self.get_mimic(split=split)
        return


    def get_mimic(self, split):
        df_labels = pd.read_csv(os.path.join(self.mimic_root, "mimic-cxr-2.0.0-chexpert.csv"))
        print("df_labels:", df_labels.shape)

        df_metadata = pd.read_csv(os.path.join(self.mimic_root, "mimic-cxr-2.0.0-metadata.csv"))
        df_metadata = df_metadata[['dicom_id', 'subject_id', 'study_id', 'ViewPosition']]
        print("df_metadata:", df_metadata.shape)

        df_split = pd.read_csv(os.path.join(self.mimic_root, "mimic-cxr-2.0.0-split.csv"))
        print("df_split:", df_split.shape)

        df_merged = df_metadata.merge(df_labels, on=['subject_id', 'study_id'], how="left")
        print("df_merged:", df_merged.shape)

        df =  df_merged.merge(df_split, on=['dicom_id', 'subject_id', 'study_id'], how="left")
        print("df:", df.shape)

        df = df[df['ViewPosition'].isin(['PA', 'AP'])]
        print("df ViewPosition:", df.shape)
        
        # print(df.head())
        df = df.fillna(0)
        df = df.replace(-1, 1)
        # print(df.head())

        if split == "train":
            df = df[df['split']=='train']
        elif split == "test":
            df = df[df['split'] == 'test']
        else:
            df = df[df['split'] == 'validate']
        df['Tuberculosis'] = 0
        cnt = 0
        for _, row in df.iterrows():
            subject_id = 'p' + str(row['subject_id'])
            study_id = 's' + str(row['study_id'])
            dicom_id = row['dicom_id'] + ".jpg"
            filename = os.path.join(subject_id[0:3], subject_id, study_id, dicom_id)
            imagePath = os.path.join(self.mimic_root, "mimic", filename)

            imageLabel = row[MIMICcolumns].to_numpy()
            # print(row)
            # print(imageLabel)
            # print([type(i) for i in imageLabel])
            imageLabel = [int(i) for i in imageLabel]
            self.listImageLabels.append(imageLabel)    
            self.listImagePaths.append(imagePath)
            cnt += 1
        print("MIMIC data available: {}".format(cnt))       
        return
        

    def get_tbx11k(self, split):
        if split == "train":
            img_dir = os.path.join(self.tbx11k_root, "train/img/")
        else:
            img_dir = os.path.join(self.tbx11k_root, "val/img/")    
        cnt = 0    
        for files in os.listdir(img_dir):    
            label_row_dict = {col: 0 for col in self.columns}
            if files.startswith("h"):
                label_row_dict['No Finding'] = 1    
            elif files.startswith("t"):    
                label_row_dict['Tuberculosis'] = 1    
            imageLabel = [int(label_row_dict[col]) for col in self.columns] 
            self.listImageLabels.append(imageLabel)    
            self.listImagePaths.append(os.path.join(img_dir, files))
            cnt += 1
        print("TB data available in TBX11k: {}".format(cnt))          
        return 


    def get_montegomery(self, split):
        montegomery_df = pd.read_csv(os.path.join(self.montegomery_root, "Montgomery.csv"))
        shenxhen_df = pd.read_csv(os.path.join(self.montegomery_root, "shenxhen.csv"))
        cnt = 0    
        if split == "train":
            montegomery_df = montegomery_df[montegomery_df['split'] == "train"]
            shenxhen_df = shenxhen_df[shenxhen_df['split'] == "train"]
        else:
            montegomery_df = montegomery_df[montegomery_df['split'] != "train"]    
            shenxhen_df = shenxhen_df[shenxhen_df['split'] != "train"]

        for df in [montegomery_df, shenxhen_df]:
            for _, row in df.iterrows():    
                self.listImagePaths.append(os.path.join(self.montegomery_root, "image", str(row["id"]) + ".png"))
                cnt += 1
                label_row_dict = {col: 0 for col in self.columns}
                if row["ptb"] == 1:
                    label_row_dict['Tuberculosis'] = 1    
                else:
                    label_row_dict['No Finding'] = 1
                imageLabel = [int(label_row_dict[col]) for col in self.columns] 
                self.listImageLabels.append(imageLabel)     
        print("TB data available in montegomery: {}".format(cnt))  
        return            


    def get_bellarus(self, split):
        bellarus_df = pd.read_csv(os.path.join(self.bellarus_root, "bellarus.csv"))
        if split == "train":
            bellarus_df = bellarus_df[bellarus_df['split'] == "train"]
        else:
            bellarus_df = bellarus_df[bellarus_df['split'] != "train"]    

        cnt = 0    
        for _, row in bellarus_df.iterrows():    
            image_name = os.path.join(self.bellarus_root, "images", row["filename"].replace(".dcm", ".png"))
            if os.path.exists(image_name):
                self.listImagePaths.append(image_name)
                cnt += 1
                label_row_dict = {col: 0 for col in self.columns}
                if row["tb_indicator"] == 1:
                    label_row_dict['Tuberculosis'] = 1    
                else:
                    label_row_dict['No Finding'] = 1
                imageLabel = [int(label_row_dict[col]) for col in self.columns] 
                self.listImageLabels.append(imageLabel)  
        print("TB data available in bellarus: {}".format(cnt))    
        return
    

    def get_vindr(self, split):
        if split == "train":
            annotation_file = os.path.join(self.vindr_root, "annotations/vindr_mimic_mapped_labels_train.csv")
            image_root = os.path.join(self.vindr_root, "train_png")
        else:    
            annotation_file = os.path.join(self.vindr_root, "annotations/vindr_mimic_mapped_labels_test.csv")
            image_root = os.path.join(self.vindr_root, "test_png")
        df_annotations = pd.read_csv(annotation_file)

        cnt = 0
        for _, row in df_annotations.iterrows():
            imageLabel = row[self.columns].to_numpy()
            imageLabel = [int(i) for i in imageLabel]
            imagePath = os.path.join(image_root, row["image_id"]+".png")    
            self.listImagePaths.append(imagePath)
            self.listImageLabels.append(imageLabel)  
            cnt += 1
        print("TB data available in vindr: {}".format(cnt))
        return
    
    #-------------------------------------------------------------------------------- 
    
    def __getitem__(self, index):
        
        imagePath = self.listImagePaths[index]
        
        imageData = Image.open(imagePath).convert('RGB')
        imageLabel= torch.FloatTensor(self.listImageLabels[index])  
        
        if self.transform != None: 
            imageData = self.transform(imageData)
        return imageData, imageLabel
        
    #-------------------------------------------------------------------------------- 
    
    def __len__(self):
        
        return len(self.listImagePaths)
    
 #-------------------------------------------------------------------------------- 
    