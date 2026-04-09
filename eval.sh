export CUDA_VISIBLE_DEVICES=2
nohup python script/eval.py --data_root '/rhf/yl366/Mirror3D/' --ckpt /rhf/yl366/ckpts/MirrorNormal/train_20260406_141710/best.pt --visualize > logs/eval_gpu2.log 2>&1 &

# export CUDA_VISIBLE_DEVICES=2
# nohup python script/DA3_inference.py \
#   --data_root '/rhf/yl366/Mirror3D/' \
#   --save_dir './results/DA3_inference/' \
#   > logs/eval_gpu2.log 2>&1 &