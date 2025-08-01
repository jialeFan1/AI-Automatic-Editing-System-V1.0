import os
import shutil
import subprocess
import json
import time
from google.cloud import translate_v2 as translate
from google.cloud import texttospeech
from google.cloud import speech_v1p1beta1 as speech
import pysrt
from pydub import AudioSegment
from pydub.silence import split_on_silence
from spleeter.separator import Separator

# 设置 Google Cloud API 密钥路径
os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = '/Users/fan/Desktop/密钥/massive-journal-426823-a3-387c9f31f310.json'

# 配置
input_folder = '/Users/fan/Desktop/duanju'
output_folder = f'{input_folder}-translated'
os.makedirs(output_folder, exist_ok=True)

# 初始化 Google Cloud Translation 客户端
translate_client = translate.Client()

# 初始化 Google Cloud Speech-to-Text 客户端
speech_client = speech.SpeechClient()

# 初始化 Google Cloud Text-to-Speech 客户端
tts_client = texttospeech.TextToSpeechClient()

def text_to_speech(text, output_file):
    input_text = texttospeech.SynthesisInput(text=text)
    voice = texttospeech.VoiceSelectionParams(
        language_code="en-US",
        ssml_gender=texttospeech.SsmlVoiceGender.NEUTRAL
    )
    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.MP3
    )

    response = tts_client.synthesize_speech(
        input=input_text, voice=voice, audio_config=audio_config
    )

    with open(output_file, "wb") as out:
        out.write(response.audio_content)
    print(f"Audio content written to {output_file}")

def transcribe_speech(audio_path, sample_rate_hertz):
    with open(audio_path, "rb") as audio_file:
        content = audio_file.read()

    audio = speech.RecognitionAudio(content=content)
    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        sample_rate_hertz=sample_rate_hertz,
        language_code="zh-CN",
        enable_word_time_offsets=True,
    )

    response = speech_client.recognize(config=config, audio=audio)

    transcriptions = []
    for result in response.results:
        alternative = result.alternatives[0]
        words = [{"start": word.start_time.total_seconds(), "end": word.end_time.total_seconds(), "word": word.word} for word in alternative.words]
        transcriptions.append({
            "transcript": alternative.transcript,
            "words": words
        })

    return transcriptions

def translate_text(text, target_language='en'):
    result = translate_client.translate(text, target_language=target_language)
    return result['translatedText']

def main():
    # 初始化 Spleeter（用于分离音轨）
    separator = Separator('spleeter:2stems')

    # 开始总计时
    start_total_time = time.time()

    # 处理每个视频文件
    for filename in os.listdir(input_folder):
        if filename.endswith('.mp4'):
            start_time = time.time()
            print(f"Processing {filename}...")

            video_path = os.path.join(input_folder, filename)
            audio_path = os.path.join(input_folder, 'audio.wav')
            vocals_path = os.path.join(input_folder, 'vocals.wav')
            accompaniment_path = os.path.join(input_folder, 'accompaniment.wav')
            transcribed_json_path = os.path.join(input_folder, 'transcribed_text.json')
            translated_json_path = os.path.join(input_folder, 'translated_text.json')
            synthesized_audio_folder = os.path.join(input_folder, 'synthesized_audio_segments')
            translated_subtitles_path = os.path.join(input_folder, 'translated_subtitles.srt')
            output_video_path = os.path.join(output_folder, filename)

            os.makedirs(synthesized_audio_folder, exist_ok=True)

            # 提取音频
            subprocess.run(['ffmpeg', '-i', video_path, '-q:a', '0', '-map', 'a', audio_path], check=True)

            # 分离音轨
            separator.separate_to_file(audio_path, input_folder)
            shutil.move(os.path.join(input_folder, 'audio', 'vocals.wav'), vocals_path)
            shutil.move(os.path.join(input_folder, 'audio', 'accompaniment.wav'), accompaniment_path)
            shutil.rmtree(os.path.join(input_folder, 'audio'))

            # 读取音频
            audio = AudioSegment.from_wav(vocals_path)

            # 分割音频为小段
            audio_chunks = split_on_silence(audio, silence_thresh=-50, min_silence_len=500, keep_silence=250)

            # 对每个音频片段进行处理
            transcriptions = []
            for i, chunk in enumerate(audio_chunks):
                chunk_path = os.path.join(synthesized_audio_folder, f'chunk_{i}.wav')
                chunk.export(chunk_path, format="wav")

                try:
                    chunk_transcriptions = transcribe_speech(chunk_path, chunk.frame_rate)
                    transcriptions.extend(chunk_transcriptions)
                    print(f"Transcribed chunk {i} successfully.")
                except Exception as e:
                    print(f"Error transcribing chunk {i}: {str(e)}")
                    continue

            # 保存转录文本
            with open(transcribed_json_path, 'w', encoding='utf-8') as file:
                json.dump(transcriptions, file, ensure_ascii=False, indent=4)
            print(f"Saved transcriptions to {transcribed_json_path}")

            # 翻译文本
            translated_segments = []
            for segment in transcriptions:
                chinese_text = segment['transcript']
                translated_text = translate_text(chinese_text)
                translated_segments.append({
                    'start_time': segment['words'][0]['start'],
                    'end_time': segment['words'][-1]['end'],
                    'translated_text': translated_text
                })

            # 保存翻译后的带时间戳的文本
            with open(translated_json_path, 'w', encoding='utf-8') as file:
                json.dump(translated_segments, file, ensure_ascii=False, indent=4)
            print(f"Saved translations to {translated_json_path}")

            # 生成带时间戳的英文字幕
            subs = pysrt.SubRipFile()
            for i, segment in enumerate(translated_segments):
                start_time = segment['start_time']
                end_time = segment['end_time']
                translated_text = segment['translated_text']

                # 确保字幕行数限制在一行
                if len(translated_text) > 40:
                    translated_text = translated_text[:37] + '...'

                sub = pysrt.SubRipItem(
                    index=i + 1,
                    start=pysrt.SubRipTime(seconds=start_time),
                    end=pysrt.SubRipTime(seconds=end_time),
                    text=translated_text
                )
                subs.append(sub)

            # 保存为 SRT 文件
            subs.save(translated_subtitles_path, encoding='utf-8')
            print(f"Saved subtitles to {translated_subtitles_path}")

            # 使用 Google Cloud Text-to-Speech 逐句生成英文音频片段
            full_audio = AudioSegment.silent(duration=0)
            for i, segment in enumerate(translated_segments):
                start_time_ms = int(segment['start_time'] * 1000)
                end_time_ms = int(segment['end_time'] * 1000)
                translated_text = segment['translated_text']

                segment_audio_path = os.path.join(synthesized_audio_folder, f'segment_{i}.mp3')
                text_to_speech(translated_text, segment_audio_path)

                segment_audio = AudioSegment.from_mp3(segment_audio_path)

                # 合并音频片段，保持原有时间长度
                if len(segment_audio) < end_time_ms - start_time_ms:
                    segment_audio += AudioSegment.silent(duration=(end_time_ms - start_time_ms - len(segment_audio)))
                full_audio += segment_audio

            synthesized_audio_path = os.path.join(input_folder, 'synthesized_audio.wav')
            full_audio.export(synthesized_audio_path, format="wav")
            print(f"Saved synthesized audio to {synthesized_audio_path}")

            # 重新合并语音和背景音乐
            accompaniment = AudioSegment.from_wav(accompaniment_path)
            combined_audio = accompaniment.overlay(full_audio)
            combined_audio_path = os.path.join(input_folder, 'combined_audio.wav')
            combined_audio.export(combined_audio_path, format="wav")
            print(f"Saved combined audio to {combined_audio_path}")

            # 重新嵌入音频和字幕
            subprocess.run(['ffmpeg', '-i', video_path, '-i', combined_audio_path, '-c:v', 'copy', '-map', '0:v:0', '-map', '1:a:0', '-vf', f"subtitles={translated_subtitles_path}", output_video_path], check=True)
            print(f"Saved final video to {output_video_path}")

            # 清理临时文件
            os.remove(audio_path)
            os.remove(vocals_path)
            os.remove(accompaniment_path)
            os.remove(transcribed_json_path)
            os.remove(translated_json_path)
            shutil.rmtree(synthesized_audio_folder)
            os.remove(synthesized_audio_path)
            os.remove(combined_audio_path)
            os.remove(translated_subtitles_path)

            # 记录并显示处理时间
            end_time = time.time()
            process_time = end_time - start_time
            print(f"Processed {filename} in {process_time:.2f} seconds")

    # 记录并显示总时间
    end_total_time = time.time()
    total_time = end_total_time - start_total_time
    print(f"Total processing time: {total_time:.2f} seconds")

    print("All videos have been processed and saved to:", output_folder)

if __name__ == '__main__':
    main()
