CUDA_VISIBLE_DEVICES=1 nohup python script/train.py \
  --data_root '/rhf/yl366/Mirror3D/' \
  --epochs 50 \
  --batch_size 1 \
  --max_frames 20 \
  --min_frames 2 \
  --w_integrability 0.1 \
  --w_weingarten 0.1 \
  > logs/run_gpu1.log 2>&1 &