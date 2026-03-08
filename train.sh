export CUDA_VISIBLE_DEVICES=6

python script/train.py --data_root '/rhf/yl366/Mirror3D/' --num_frames 2 --epochs 50 --use_mask --use_flow\
    --batch_size 16 --num_workers 8 --lr 1e-4 --weight_decay 1e-4 --w_integrability 0.1 --w_weingarten 0.1