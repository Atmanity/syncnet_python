from stream.stream import STREAM

num_frame = 245 # evaluate using first 40 frames of each video
real_dir = '/mnt/ext-hdd/ytchang/datasets/FLOAT/quantitative_eval/influencers/catherine/listening/clip/' # contains *.mp4 files
fake_dir = '/mnt/ext-hdd/ytchang/datasets/FLOAT/quantitative_eval/influencers/catherine/listening/generated/good/' # contains *.mp4 files

stream = STREAM(num_frame=num_frame, model='dinov2')
real_skewness, real_mean_signal = stream.calculate_skewness(real_dir, 'cuda', batch_size=4)
fake_skewness, fake_mean_signal = stream.calculate_skewness(fake_dir, 'cuda', batch_size=4)

stream_T = stream.stream_T(real_skewness, fake_skewness)
print('STREAM-T:', stream_T)