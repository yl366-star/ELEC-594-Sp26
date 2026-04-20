export PYTORCH_ALLOC_CONF=expandable_segments:True

CUDA_VISIBLE_DEVICES=2 conda run -n DAv3 nohup python script/train.py \
  --data_root '/home/yl366/temp_dataset/processed_dataset_merged/' \
  --epochs 100 \
  --batch_size 1 \
  --max_frames 40 \
  --min_frames 10 \
  --lr 5e-5 \
  --w_mask 1.0 \
  --w_normal 10.0 \
  --w_physics 2.0 \
  --w_divergence 2.0 \
  --num_workers 4 \
  --use_gt_camera \
  --epoch_subset 1000 \
  --val_subset 200 \
  --save_every_epochs 10 \
  --run_name E \
  > logs/train_E.log 2>&1 &
echo "Setting E PID: $!"
