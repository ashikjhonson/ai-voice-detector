"""
Deepfake Voice Detector - Enhanced implementation with calibrated features
Based on empirical analysis of AI vs Human voice characteristics
"""

import torch
import librosa
import numpy as np
from scipy import signal
import warnings
warnings.filterwarnings('ignore')

class DeepfakeVoiceDetector:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.sample_rate = 16000
        
        # Initialize audio processor
        self.audio_processor = AudioProcessor(target_sr=self.sample_rate)
        self.feature_extractor = FeatureExtractor(sample_rate=self.sample_rate)
        
    def predict(self, audio_path):
        """Main prediction method"""
        try:
            # Preprocess audio
            waveform, sample_rate = self.audio_processor.load_and_preprocess(audio_path)
            
            if waveform is None:
                return {"error": "Could not process audio file"}
            
            # Extract comprehensive features
            features = self.feature_extractor.extract_all_features(waveform)
            
            # Get prediction (ensemble by default)
            result = self._ensemble_prediction(features)
            
            # Add audio info and debug features to result
            result.update({
                "audio_duration": len(waveform) / sample_rate,
                "sample_rate": sample_rate,
                "debug_features": features
            })
            
            return result
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"error": f"Prediction failed: {str(e)}"}
    
    def _basic_prediction(self, features):
        """
        Calibrated prediction based on empirical analysis.
        
        Key findings from real AI vs Human voice analysis:
        - AI voices have HIGHER pitch variation (overcompensate to sound natural)
        - AI voices have LOWER HNR (less harmonic content)
        - AI voices have LOWER energy entropy (less natural variation)
        - AI voices have LOWER formant stability values
        - AI voices have HIGHER jitter and shimmer
        """
        ai_indicators = []
        human_indicators = []
        
        # Extract feature values
        hnr = features.get('hnr', 1.0)
        pitch_stability = features.get('pitch_stability', 30.0)
        energy_entropy = features.get('energy_entropy', 8.0)
        formant_stability = features.get('formant_stability', 180.0)
        jitter = features.get('jitter', 0.04)
        shimmer = features.get('shimmer', 0.18)
        spectral_flatness = features.get('spectral_flatness_mean', 0.02)
        mfcc_var = features.get('mfcc_variation', 80.0)
        spectral_bw = features.get('spectral_bandwidth_mean', 1400.0)
        zcr_var = features.get('zcr_variation', 0.1)
        
        # Scoring system: positive = AI, negative = Human
        score = 0.0
        
        # 1. HNR Analysis (Human has HIGHER HNR)
        # AI: ~0.6-0.95, Human: ~1.7+
        if hnr < 0.8:
            score += 0.4
            ai_indicators.append(f"Low HNR ({hnr:.2f}) - lacks harmonic richness")
        elif hnr < 1.2:
            score += 0.2
            ai_indicators.append(f"Moderate-low HNR ({hnr:.2f})")
        elif hnr > 1.5:
            score -= 0.35
            human_indicators.append(f"Natural HNR ({hnr:.2f})")
        
        # 2. Pitch Stability Analysis (AI has HIGHER pitch std - more variation)
        # AI: ~55-61, Human: ~17
        if pitch_stability > 45:
            score += 0.35
            ai_indicators.append(f"High pitch variation ({pitch_stability:.1f}) - overcompensating")
        elif pitch_stability > 35:
            score += 0.2
            ai_indicators.append(f"Elevated pitch variation ({pitch_stability:.1f})")
        elif pitch_stability < 25:
            score -= 0.3
            human_indicators.append(f"Natural pitch pattern ({pitch_stability:.1f})")
        
        # 3. Energy Entropy (Human has HIGHER entropy - more natural variation)
        # AI: ~6-9, Human: ~11+
        if energy_entropy < 7.0:
            score += 0.35
            ai_indicators.append(f"Low energy entropy ({energy_entropy:.1f}) - unnatural uniformity")
        elif energy_entropy < 9.0:
            score += 0.15
            ai_indicators.append(f"Moderate-low entropy ({energy_entropy:.1f})")
        elif energy_entropy > 10.0:
            score -= 0.3
            human_indicators.append(f"Natural energy variation ({energy_entropy:.1f})")
        
        # 4. Formant Stability (Human has HIGHER values)
        # AI: ~161-174, Human: ~206
        if formant_stability < 170:
            score += 0.3
            ai_indicators.append(f"Low formant variation ({formant_stability:.0f})")
        elif formant_stability < 185:
            score += 0.15
            ai_indicators.append(f"Moderate formant stability ({formant_stability:.0f})")
        elif formant_stability > 195:
            score -= 0.25
            human_indicators.append(f"Natural formant patterns ({formant_stability:.0f})")
        
        # 5. Jitter Analysis (AI tends to have HIGHER jitter)
        # AI: ~0.048-0.056, Human: ~0.033
        if jitter > 0.045:
            score += 0.25
            ai_indicators.append(f"High jitter ({jitter:.4f})")
        elif jitter > 0.038:
            score += 0.12
            ai_indicators.append(f"Elevated jitter ({jitter:.4f})")
        elif jitter < 0.035:
            score -= 0.2
            human_indicators.append(f"Natural jitter ({jitter:.4f})")
        
        # 6. Shimmer Analysis (AI tends to have HIGHER shimmer)
        # AI: ~0.18-0.21, Human: ~0.17
        if shimmer > 0.19:
            score += 0.2
            ai_indicators.append(f"High shimmer ({shimmer:.3f})")
        elif shimmer > 0.18:
            score += 0.1
            ai_indicators.append(f"Elevated shimmer ({shimmer:.3f})")
        elif shimmer < 0.175:
            score -= 0.15
            human_indicators.append(f"Natural shimmer ({shimmer:.3f})")
        
        # 7. Spectral Flatness (very low can indicate AI synthesis)
        if spectral_flatness < 0.01:
            score += 0.15
            ai_indicators.append(f"Very low spectral flatness ({spectral_flatness:.4f})")
        elif spectral_flatness > 0.025:
            score -= 0.1
            human_indicators.append(f"Natural spectral distribution ({spectral_flatness:.4f})")
        
        # 8. Spectral Bandwidth Analysis
        if spectral_bw < 1250:
            score += 0.15
            ai_indicators.append(f"Narrow bandwidth ({spectral_bw:.0f} Hz)")
        elif spectral_bw > 1550:
            score -= 0.1
            human_indicators.append(f"Natural bandwidth ({spectral_bw:.0f} Hz)")
        
        # Convert score to probability using sigmoid-like function
        # score range roughly -1.5 to +2.0
        ai_probability = 1.0 / (1.0 + np.exp(-score * 2.5))
        
        # Calculate confidence based on how many indicators triggered
        total_indicators = len(ai_indicators) + len(human_indicators)
        indicator_strength = min(total_indicators / 6.0, 1.0)  # Normalize to max of 6 strong indicators
        
        # Confidence is based on both the strength of evidence and distance from decision boundary
        distance_from_boundary = abs(ai_probability - 0.5)
        confidence = 0.5 + (indicator_strength * 0.25) + (distance_from_boundary * 0.5)
        confidence = max(0.5, min(0.98, confidence))
        
        # Make prediction
        prediction = "AI-Generated" if ai_probability > 0.5 else "Human"
        
        # Select appropriate reasons
        if prediction == "AI-Generated":
            reasons = ai_indicators if ai_indicators else ["Multiple subtle AI indicators detected"]
        else:
            reasons = human_indicators if human_indicators else ["Natural voice characteristics detected"]
        
        return {
            "prediction": prediction,
            "confidence": round(confidence, 3),
            "ai_probability": round(ai_probability, 3),
            "detection_reasons": reasons[:5]
        }
    
    def _ensemble_prediction(self, features):
        """Enhanced ensemble with multiple analysis methods"""
        basic_result = self._basic_prediction(features)
        
        # Additional spectral coherence check
        spectral_score = self._check_spectral_coherence(features)
        
        # Additional temporal consistency check
        temporal_score = self._check_temporal_consistency(features)
        
        # Weighted ensemble
        base_prob = basic_result['ai_probability']
        ensemble_prob = (base_prob * 0.7 + spectral_score * 0.15 + temporal_score * 0.15)
        
        # Recalculate confidence
        distance = abs(ensemble_prob - 0.5)
        confidence = 0.55 + (distance * 0.9)
        confidence = max(0.5, min(0.98, confidence))
        
        prediction = "AI-Generated" if ensemble_prob > 0.5 else "Human"
        
        return {
            "prediction": prediction,
            "confidence": round(confidence, 3),
            "ai_probability": round(ensemble_prob, 3),
            "detection_reasons": basic_result['detection_reasons']
        }
    
    def _check_spectral_coherence(self, features):
        """Check for spectral coherence issues typical in AI"""
        score = 0.0
        
        spectral_contrast = features.get('spectral_contrast_mean', 24.0)
        spectral_rolloff_var = features.get('spectral_rolloff_variation', 1500.0)
        
        # AI often has lower spectral rolloff variation
        if spectral_rolloff_var < 1200:
            score += 0.4
        elif spectral_rolloff_var > 1800:
            score -= 0.2
        
        return max(0.0, min(1.0, 0.5 + score))
    
    def _check_temporal_consistency(self, features):
        """Check temporal consistency patterns"""
        score = 0.0
        
        energy_entropy = features.get('energy_entropy', 8.0)
        zcr_var = features.get('zcr_variation', 0.1)
        
        # Lower entropy suggests AI
        if energy_entropy < 7.5:
            score += 0.4
        elif energy_entropy > 10.0:
            score -= 0.3
        
        return max(0.0, min(1.0, 0.5 + score))


class AudioProcessor:
    """Handles audio loading and preprocessing"""
    
    def __init__(self, target_sr=16000):
        self.target_sr = target_sr
    
    def load_and_preprocess(self, audio_path):
        """Load and preprocess audio file"""
        try:
            # Load audio file
            waveform, sample_rate = librosa.load(audio_path, sr=self.target_sr)
            
            # Convert to mono if needed
            if len(waveform.shape) > 1:
                waveform = np.mean(waveform, axis=0)
            
            # Remove silence from beginning and end
            waveform, _ = librosa.effects.trim(waveform, top_db=20)
            
            # Normalize audio
            waveform = self._normalize_audio(waveform)
            
            return waveform, sample_rate
            
        except Exception as e:
            print(f"Error loading audio: {e}")
            return None, None
    
    def _normalize_audio(self, waveform):
        """Normalize audio to [-1, 1] range"""
        max_val = np.max(np.abs(waveform))
        if max_val > 1e-8:
            return waveform / max_val
        return waveform


class FeatureExtractor:
    """Extracts audio features for detection"""
    
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
    
    def extract_all_features(self, waveform):
        """Extract comprehensive audio features"""
        features = {}
        
        # Basic spectral features
        features.update(self._extract_spectral_features(waveform))
        
        # MFCC features
        features.update(self._extract_mfcc_features(waveform))
        
        # Prosodic features
        features.update(self._extract_prosodic_features(waveform))
        
        # Quality metrics
        features.update(self._extract_quality_metrics(waveform))
        
        # Advanced features
        features.update(self._extract_advanced_features(waveform))
        
        return features
    
    def _extract_spectral_features(self, waveform):
        """Extract spectral features"""
        features = {}
        
        # Spectral centroid
        spectral_centroids = librosa.feature.spectral_centroid(y=waveform, sr=self.sample_rate)[0]
        features['spectral_centroid_mean'] = float(np.mean(spectral_centroids))
        features['spectral_centroid_std'] = float(np.std(spectral_centroids))
        
        # Spectral rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=waveform, sr=self.sample_rate)[0]
        features['spectral_rolloff_mean'] = float(np.mean(spectral_rolloff))
        features['spectral_rolloff_variation'] = float(np.std(spectral_rolloff))
        
        # Spectral bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=waveform, sr=self.sample_rate)[0]
        features['spectral_bandwidth_mean'] = float(np.mean(spectral_bandwidth))
        features['spectral_bandwidth_std'] = float(np.std(spectral_bandwidth))
        
        # Spectral contrast
        spectral_contrast = librosa.feature.spectral_contrast(y=waveform, sr=self.sample_rate)
        features['spectral_contrast_mean'] = float(np.mean(spectral_contrast))
        
        # Spectral flatness
        spectral_flatness = librosa.feature.spectral_flatness(y=waveform)[0]
        features['spectral_flatness_mean'] = float(np.mean(spectral_flatness))
        features['spectral_flatness_std'] = float(np.std(spectral_flatness))
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(waveform)[0]
        features['zcr_mean'] = float(np.mean(zcr))
        features['zcr_variation'] = float(np.std(zcr))
        
        return features
    
    def _extract_mfcc_features(self, waveform):
        """Extract MFCC features"""
        features = {}
        
        # MFCC features
        mfccs = librosa.feature.mfcc(y=waveform, sr=self.sample_rate, n_mfcc=13)
        features['mfcc_mean'] = np.mean(mfccs, axis=1).tolist()
        features['mfcc_std'] = np.std(mfccs, axis=1).tolist()
        
        # Calculate overall MFCC variation
        mfcc_global_std = np.std(mfccs)
        features['mfcc_variation'] = float(mfcc_global_std)
        
        return features
    
    def _extract_prosodic_features(self, waveform):
        """Extract prosodic features (pitch, energy, etc.)"""
        features = {}
        
        # Pitch analysis using pyin
        try:
            f0, voiced_flag, voiced_probs = librosa.pyin(
                waveform,
                fmin=librosa.note_to_hz('C2'),
                fmax=librosa.note_to_hz('C7'),
                sr=self.sample_rate
            )
            
            # Remove NaN values
            f0_clean = f0[~np.isnan(f0)]
            
            if len(f0_clean) > 0:
                features['pitch_mean'] = float(np.mean(f0_clean))
                features['pitch_std'] = float(np.std(f0_clean))
                features['pitch_stability'] = float(np.std(f0_clean))
                
                # Jitter (pitch period variation)
                if len(f0_clean) > 1:
                    pitch_diff = np.abs(np.diff(f0_clean))
                    jitter = np.mean(pitch_diff) / np.mean(f0_clean) if np.mean(f0_clean) > 0 else 0
                    features['jitter'] = float(jitter)
                else:
                    features['jitter'] = 0.0
            else:
                features['pitch_mean'] = 0.0
                features['pitch_std'] = 0.0
                features['pitch_stability'] = 0.0
                features['jitter'] = 0.0
        except:
            features['pitch_mean'] = 0.0
            features['pitch_std'] = 0.0
            features['pitch_stability'] = 0.0
            features['jitter'] = 0.0
        
        # RMS energy
        rms = librosa.feature.rms(y=waveform)[0]
        features['rms_mean'] = float(np.mean(rms))
        features['rms_std'] = float(np.std(rms))
        
        # Shimmer (amplitude variation between periods)
        if len(rms) > 1:
            rms_diff = np.abs(np.diff(rms))
            shimmer = np.mean(rms_diff) / np.mean(rms) if np.mean(rms) > 0 else 0
            features['shimmer'] = float(shimmer)
        else:
            features['shimmer'] = 0.0
        
        # Voice activity
        energy_threshold = np.percentile(rms, 30)
        voice_activity = np.mean(rms > energy_threshold)
        features['voice_activity_ratio'] = float(voice_activity)
        
        return features
    
    def _extract_quality_metrics(self, waveform):
        """Extract audio quality metrics"""
        features = {}
        
        # Amplitude variation
        amplitude_mean = np.mean(np.abs(waveform))
        amplitude_std = np.std(waveform)
        if amplitude_mean > 1e-8:
            features['amplitude_variation'] = float(amplitude_std / amplitude_mean)
        else:
            features['amplitude_variation'] = float(amplitude_std)
        
        # Harmonic-to-noise ratio
        try:
            harmonic, percussive = librosa.effects.hpss(waveform)
            harmonic_energy = np.sum(harmonic ** 2)
            percussive_energy = np.sum(percussive ** 2)
            
            if percussive_energy > 1e-8:
                hnr = harmonic_energy / percussive_energy
            else:
                hnr = 20.0
            
            hnr = np.clip(hnr, 0.1, 100.0)
            features['hnr'] = float(hnr)
        except:
            features['hnr'] = 5.0
        
        return features
    
    def _extract_advanced_features(self, waveform):
        """Extract advanced features for AI detection"""
        features = {}
        
        # Energy entropy
        try:
            rms = librosa.feature.rms(y=waveform)[0]
            rms_normalized = rms / (np.sum(rms) + 1e-8)
            rms_normalized = rms_normalized[rms_normalized > 1e-10]
            
            if len(rms_normalized) > 0:
                energy_entropy = -np.sum(rms_normalized * np.log2(rms_normalized + 1e-10))
                features['energy_entropy'] = float(energy_entropy)
            else:
                features['energy_entropy'] = 0.0
        except:
            features['energy_entropy'] = 8.0
        
        # Formant stability estimation
        try:
            stft = librosa.stft(waveform)
            magnitude = np.abs(stft)
            
            formant_estimates = []
            for frame in magnitude.T[:100]:
                peaks, _ = signal.find_peaks(frame, height=np.percentile(frame, 75))
                if len(peaks) > 0:
                    formant_estimates.append(np.std(peaks))
            
            if len(formant_estimates) > 0:
                features['formant_stability'] = float(np.mean(formant_estimates))
            else:
                features['formant_stability'] = 180.0
        except:
            features['formant_stability'] = 180.0
        
        return features
