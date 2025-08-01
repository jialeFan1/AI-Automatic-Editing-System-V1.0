import os
import numpy as np
import librosa

def preprocess_audio(file_path):
    y, sr = librosa.load(file_path, sr=22050)
    mel_spectrogram = librosa.feature.melspectrogram(y, sr=sr, n_mels=80)
    log_mel_spectrogram = librosa.power_to_db(mel_spectrogram)
    return log_mel_spectrogram

def save_preprocessed_data(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    for filename in os.listdir(input_folder):
        if filename.endswith('.wav'):
            file_path = os.path.join(input_folder, filename)
            mel_spectrogram = preprocess_audio(file_path)
            np.save(os.path.join(output_folder, filename.replace('.wav', '.npy')), mel_spectrogram)

save_preprocessed_data('data/train/audio', 'data/train/preprocessed')
save_preprocessed_data('data/val/audio', 'data/val/preprocessed')
save_preprocessed_data('data/test/audio', 'data/test/preprocessed')
