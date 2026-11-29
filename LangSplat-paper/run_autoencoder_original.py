"""Run the official autoencoder architecture/loss/default epochs on all views."""
from pathlib import Path
import os
import runpy
import sys
import torch
import argparse

parser=argparse.ArgumentParser()
parser.add_argument('--dataset_path',default='E:/langsplat-data/official/preprocessed/sofa')
parser.add_argument('--dataset_name',default='sofa-original-retrain')
parser.add_argument('--disable_anomaly_debug',action='store_true')
args=parser.parse_args()

root=Path(__file__).resolve().parent
torch.manual_seed(0)  # Trial seed; the paper does not specify an AE seed.
os.chdir(root/'autoencoder')
sys.path.insert(0,str(root/'autoencoder'))
sys.argv=['train.py','--dataset_path',args.dataset_path,
          '--dataset_name',args.dataset_name,'--lr','0.0007','--num_epochs','100']
if args.disable_anomaly_debug:sys.argv.append('--disable_anomaly_debug')
runpy.run_path(str(root/'autoencoder/train.py'),run_name='__main__')
