export CUDA_VISIBLE_DEVICES=2
nohup python script/eval.py --data_root '/rhf/yl366/Mirror3D/' --ckpt /rhf/yl366/ckpts/MirrorNormal/train_20260324_174957/best.pt > logs/eval_gpu0.log 2>&1 &