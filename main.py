#!/usr/bin/env python3
"""
Main entry point for Deepfake Voice Detector
"""

import argparse
import os
import sys
from detector import DeepfakeVoiceDetector

def main():
    parser = argparse.ArgumentParser(description='Deepfake Voice Detector')
    parser.add_argument('audio_path', help='Path to audio file to analyze')
    
    args = parser.parse_args()
    
    # Check if audio file exists
    if not os.path.exists(args.audio_path):
        print(f"Error: Audio file '{args.audio_path}' not found!")
        sys.exit(1)
    
    # Initialize detector
    # print("Initializing Deepfake Voice Detector...")
    detector = DeepfakeVoiceDetector()
    
    # Process the audio file
    # print(f"Analyzing audio: {args.audio_path}")
    result = detector.predict(args.audio_path)

    prediction = result.get('prediction', 'Human')
    confidence = result.get('confidence', 0.5)
    if prediction == "Human":
        natural_score = confidence * 10
    else:
        natural_score = (1 - confidence) * 10
    natural_score = max(0.0, min(10.0, natural_score))
    
    # Display results
    # print("\n" + "="*60)
    # print("DEEPFAKE VOICE DETECTION RESULTS")
    # print("="*60)
    # print(f"Audio File: {args.audio_path}")
    print(f"{prediction}")
    print(f"{confidence:.3f}")
    print(f"AI Probability: {result['ai_probability']:.3f}")
    print(f"Duration: {result['audio_duration']:.2f}s")
    print(f"Natural Speaking: {natural_score:.1f}/10")
    # print(f"Sample Rate: {result['sample_rate']} Hz")
    
    # if result.get('detection_reasons'):
    #     print("\nDetection Analysis:")
    #     for reason in result['detection_reasons']:
    #         print(f"  • {reason}")
    
    # Debug: Show key feature values
    # if result.get('debug_features'):
    #     print("\nKey Features (for debugging):")
    #     features = result['debug_features']
    #     print(f"  Amplitude Variation: {features.get('amplitude_variation', 0):.4f}")
    #     print(f"  Spectral Flatness: {features.get('spectral_flatness_mean', 0):.4f}")
    #     print(f"  HNR: {features.get('hnr', 0):.4f}")
    #     print(f"  MFCC Variation: {features.get('mfcc_variation', 0):.4f}")
    #     print(f"  Pitch Stability: {features.get('pitch_stability', 0):.4f}")
    #     print(f"  Spectral Bandwidth: {features.get('spectral_bandwidth_mean', 0):.2f}")
    #     print(f"  Voice Activity Ratio: {features.get('voice_activity_ratio', 0):.4f}")

if __name__ == "__main__":
    main()