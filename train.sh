CUDA_VISIBLE_DEVICES=3 nohup python script/train.py \
  --data_root '/rhf/yl366/Mirror3D/' \
  --epochs 20 \
  --batch_size 1 \
  --max_frames 30 \
  --min_frames 2 \
  --w_physics 0.1 \
  --w_divergence 0.1 \
  --w_weingarten 0.05 \
  --w_integrability 0.05 \
  > logs/run_gpu3.log 2>&1 &