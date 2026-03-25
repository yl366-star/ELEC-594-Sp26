CUDA_VISIBLE_DEVICES=0 nohup python script/train.py \
  --data_root '/rhf/yl366/Mirror3D/' \
  --epochs 50 \
  --batch_size 1 \
  --max_frames 20 \
  --min_frames 2 \
  > logs/run_gpu0.log 2>&1 &