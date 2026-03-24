export CUDA_VISIBLE_DEVICES=1

python script/train.py --data_root '/rhf/yl366/Mirror3D/'  --epochs 50 --use_mask --use_flow
