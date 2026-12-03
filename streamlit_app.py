import streamlit as st
from PIL import Image
import numpy as np
from gtts import gTTS
import tempfile
import os
import base64

# Use TensorFlow Lite if available, otherwise fall back to TensorFlow
try:
    import tflite_runtime.interpreter as tflite
    USE_TFLITE = True
except:
    USE_TFLITE = False
    import tensorflow as tf
    from tensorflow.keras.models import load_model as keras_load_model
    from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Page configuration
st.set_page_config(page_title="Currency Classifier", layout="centered", initial_sidebar_state="collapsed")

# Custom CSS for better styling
st.markdown("""
<style>
    body {
        font-family: 'Arial', sans-serif;
    }
    .metric-container {
        padding: 20px;
        border-radius: 10px;
        background-color: #f0f2f6;
        text-align: center;
    }
    h1 {
        color: #1f77b4;
        text-align: center;
    }
    h3 {
        color: #333;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_func():
    """Load model (TFLite or Keras)"""
    if USE_TFLITE:
        interpreter = tflite.Interpreter(model_path="best_currency_classifier.tflite")
        interpreter.allocate_tensors()
        return interpreter
    else:
        return keras_load_model('best_currency_classifier.h5')

@st.cache_resource
def get_session_state():
    """Initialize session state"""
    return {
        'image_size': 224,
        'class_names': ['10', '20', '50', '100', '200', '500'],
        'hindi_numbers': {
            '10': 'दस',
            '20': 'बीस',
            '50': 'पचास',
            '100': 'सौ',
            '200': 'दो सौ',
            '500': 'पांच सौ'
        },
        'prediction_buffer': [],  # Enhanced buffer with denomination + confidence history
        'max_buffer_size': 5
    }

def preprocess_image(img_array):
    """Apply enhanced preprocessing matching tkinter (histogram equalization per channel)"""
    # Convert to float32 for better precision
    img = img_array.astype(np.float32)
    
    # Normalize to [0, 1]
    img = img / 255.0
    
    # Apply histogram equalization per channel (SAME AS TKINTER)
    for channel in range(3):
        img_channel = img[:, :, channel]
        p2, p98 = np.percentile(img_channel, (2, 98))
        img[:, :, channel] = np.clip(img_channel, p2, p98)
        img[:, :, channel] = (img_channel - p2) / (p98 - p2 + 1e-7)
    
    # Ensure values are in [0, 1]
    img = np.clip(img, 0, 1)
    
    return img

def predict_currency(image_path):
    """Make prediction on the image using TFLite or Keras"""
    try:
        model = load_model_func()
        session_state = get_session_state()
        
        # Handle both file paths and file objects
        if isinstance(image_path, str):
            # Direct file path
            img = load_img(image_path, target_size=(session_state['image_size'], session_state['image_size']))
            img_array = img_to_array(img)
        else:
            # Streamlit file uploader object - save to temp first
            import tempfile
            file_name = image_path.name if hasattr(image_path, 'name') else 'image.jpg'
            file_ext = os.path.splitext(file_name)[1] if file_name else '.jpg'
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
                tmp.write(image_path.getbuffer())
                tmp_path = tmp.name
            
            # Load using Keras (SAME AS TKINTER for consistency)
            img = load_img(tmp_path, target_size=(session_state['image_size'], session_state['image_size']))
            img_array = img_to_array(img)
            
            try:
                os.unlink(tmp_path)
            except:
                pass
        
        # Apply enhanced preprocessing (SAME AS TKINTER)
        processed_img = preprocess_image(img_array)
        img_array = np.expand_dims(processed_img, axis=0).astype(np.float32)
        
        if USE_TFLITE:
            # TFLite inference
            input_details = model.get_input_details()
            output_details = model.get_output_details()
            
            model.set_tensor(input_details[0]['index'], img_array)
            model.invoke()
            
            predictions_raw = model.get_tensor(output_details[0]['index'])[0]
        else:
            # Keras inference
            predictions_raw = model.predict(img_array, verbose=0)[0]
        
        predicted_class = np.argmax(predictions_raw)
        sorted_indices = np.argsort(predictions_raw)[::-1]
        top_2_diff = predictions_raw[sorted_indices[0]] - predictions_raw[sorted_indices[1]]
        is_valid = top_2_diff >= 0.01
        
        return is_valid, predicted_class, predictions_raw, sorted_indices, processed_img
        
    except Exception as e:
        st.error(f"Error in prediction: {str(e)}")
        return False, None, None, None

def get_adaptive_message(confidence, denomination, language, is_stable):
    """Generate adaptive message based on aggregated confidence and stability"""
    session_state = get_session_state()
    
    # Check stability first
    if not is_stable:
        if language == "English":
            text = "Prediction unstable. Please hold the note steady and try again."
            lang = 'en'
        else:  # Hindi
            text = "भविष्यवाणी अस्थिर है। कृपया नोट को स्थिर रखें और दोबारा कोशिश करें।"
            lang = 'hi'
        return text, lang
    
    if language == "English":
        if confidence > 0.85:
            text = f"I've identified this as {denomination} rupees note"
            lang = 'en'
        elif confidence >= 0.70:
            text = f"This looks like {denomination} rupees, but I'm not completely sure. Please try again"
            lang = 'en'
        elif confidence >= 0.50:
            text = "The note is not clearly visible. Please hold the note flat and ensure good lighting."
            lang = 'en'
        else:
            text = "I am unable to identify this note. Move the note slightly closer to the camera and try in better lighting."
            lang = 'en'
    else:  # Hindi
        hindi_number = session_state['hindi_numbers'][str(denomination)]
        if confidence > 0.85:
            text = f"{hindi_number} रुपये का नोट पहचाना गया।"
            lang = 'hi'
        elif confidence >= 0.70:
            text = f"{hindi_number} रुपये का नोट हो सकता है, लेकिन पूरी तरह निश्चित नहीं। कृपया दोबारा प्रयास करें।"
            lang = 'hi'
        elif confidence >= 0.50:
            text = "नोट स्पष्ट रूप से दिखाई नहीं दे रहा है। कृपया नोट को समतल रखें और अच्छी रोशनी सुनिश्चित करें।"
            lang = 'hi'
        else:
            text = "मुद्रा नोट की पहचान नहीं हो सकी। नोट को कैमरे के करीब लाएं और बेहतर रोशनी में दोबारा प्रयास करें।"
            lang = 'hi'
    
    return text, lang

def aggregate_confidence(confidence_value):
    """
    Multi-frame confidence aggregation for improved stability
    Maintains a buffer of recent confidence scores and returns average
    """
    session_state = get_session_state()
    
    # Add current confidence to buffer
    session_state['confidence_buffer'].append(confidence_value)
    
    # Keep buffer size limited
    if len(session_state['confidence_buffer']) > session_state['max_buffer_size']:
        session_state['confidence_buffer'].pop(0)
    
    # Return aggregated (averaged) confidence
    aggregated_confidence = np.mean(session_state['confidence_buffer'])
    return aggregated_confidence

def add_to_prediction_buffer(denomination, confidence):
    """Add prediction to buffer with denomination and confidence"""
    session_state = get_session_state()
    
    prediction_entry = {
        "label": denomination,
        "confidence": confidence
    }
    
    session_state['prediction_buffer'].append(prediction_entry)
    
    # Keep buffer size limited
    if len(session_state['prediction_buffer']) > session_state['max_buffer_size']:
        session_state['prediction_buffer'].pop(0)

def get_prediction_buffer_denominations():
    """Get list of denominations from buffer"""
    session_state = get_session_state()
    return [entry['label'] for entry in session_state['prediction_buffer']]

def get_majority_prediction():
    """
    Determine final denomination using majority voting
    Returns: (winning_denomination, is_stable)
    """
    session_state = get_session_state()
    
    if not session_state['prediction_buffer']:
        return None, False
    
    # Count occurrences of each denomination
    from collections import Counter
    denominations = get_prediction_buffer_denominations()
    denomination_counts = Counter(denominations)
    
    # Get the most common denomination
    most_common_denom, count = denomination_counts.most_common(1)[0]
    
    # Check stability: if more than 2 different denominations, it's unstable
    unique_denoms = len(denomination_counts)
    is_stable = unique_denoms <= 2
    
    return most_common_denom, is_stable

def get_aggregated_confidence_for_winning_denom(winning_denom):
    """Compute average confidence only for the winning denomination"""
    session_state = get_session_state()
    
    winning_confidences = [
        entry['confidence'] for entry in session_state['prediction_buffer']
        if entry['label'] == winning_denom
    ]
    
    if not winning_confidences:
        return 0.0
    
    return np.mean(winning_confidences)

def print_debug_info(raw_pred, raw_conf, winning_pred, is_stable):
    """Print debug information to console"""
    session_state = get_session_state()
    
    denominations_in_buffer = get_prediction_buffer_denominations()
    aggregated_conf = get_aggregated_confidence_for_winning_denom(winning_pred)
    
    print("\n" + "="*60)
    print("🔍 DEBUG: MULTI-FRAME STABILITY ANALYSIS")
    print("="*60)
    print(f"Raw Prediction: {raw_pred}")
    print(f"Raw Confidence: {raw_conf:.4f}")
    print(f"Prediction Buffer: {denominations_in_buffer}")
    print(f"Final Prediction (Majority Vote): {winning_pred}")
    print(f"Aggregated Confidence (for {winning_pred}): {aggregated_conf:.4f}")
    print(f"Stability Status: {'✅ STABLE' if is_stable else '❌ UNSTABLE'}")
    print("="*60 + "\n")

def fragment_image(img_array, grid_size=3, overlap_ratio=0.25):
    """
    Divide image into 3x3 overlapping grid (9 fragments)
    Input: 224x224x3 image array
    overlap_ratio: Amount of overlap between fragments (0.25 = 25%)
    Returns: List of 9 fragments (224x224x3 each)
    """
    h, w = img_array.shape[:2]
    
    # Calculate fragment size with overlap
    # For 3x3 grid with 25% overlap: fragment_size = ~93, step = ~56
    base_fragment_size = h // grid_size  # 224/3 ≈ 74
    overlap_pixels = int(base_fragment_size * overlap_ratio)  # ~18 pixels
    step = base_fragment_size - overlap_pixels  # ~56 pixels
    fragment_size = int(base_fragment_size + overlap_pixels)  # ~93 pixels
    
    fragments = []
    
    for i in range(grid_size):
        for j in range(grid_size):
            y_start = i * step
            x_start = j * step
            
            # Ensure we don't exceed bounds
            y_end = min(y_start + fragment_size, h)
            x_end = min(x_start + fragment_size, w)
            
            # Adjust start if we hit bounds
            if y_end - y_start < fragment_size:
                y_start = max(0, h - fragment_size)
            if x_end - x_start < fragment_size:
                x_start = max(0, w - fragment_size)
            
            y_end = min(y_start + fragment_size, h)
            x_end = min(x_start + fragment_size, w)
            
            fragment = img_array[y_start:y_end, x_start:x_end]
            
            # Resize fragment back to 224x224 for model input
            fragment_pil = Image.fromarray((fragment * 255).astype(np.uint8))
            fragment_pil = fragment_pil.resize((224, 224), Image.Resampling.LANCZOS)
            fragment_resized = np.array(fragment_pil) / 255.0
            
            fragments.append(fragment_resized)
    
    return fragments

def classify_fragments(fragments, model, predictions_raw):
    """
    Classify all fragments using BATCH INFERENCE for better performance
    All 9 fragments processed simultaneously instead of sequentially
    Returns: List of dicts with label, confidence, probabilities
    """
    # Stack all fragments into batch (9, 224, 224, 3)
    batch = np.stack([f.astype(np.float32) for f in fragments], axis=0)
    
    if USE_TFLITE:
        # TFLite batch inference
        model.set_tensor(model.get_input_details()[0]['index'], batch)
        model.invoke()
        batch_predictions = model.get_tensor(model.get_output_details()[0]['index'])
    else:
        # Keras batch inference (9x faster than sequential)
        batch_predictions = model.predict(batch, verbose=0)
    
    fragment_predictions = []
    for pred in batch_predictions:
        pred_class = np.argmax(pred)
        confidence = pred[pred_class]
        
        fragment_predictions.append({
            'label': pred_class,
            'confidence': float(confidence),
            'probabilities': pred
        })
    
    return fragment_predictions

def confidence_weighted_voting(fragment_predictions):
    """
    Weighted voting based on confidence scores
    Returns: (winning_denomination_idx, weighted_scores, average_scores)
    """
    weighted_scores = {}
    
    for fp in fragment_predictions:
        label = fp['label']
        confidence = fp['confidence']
        
        if label not in weighted_scores:
            weighted_scores[label] = []
        weighted_scores[label].append(confidence)
    
    # Average confidence for each denomination
    average_scores = {label: np.mean(confs) for label, confs in weighted_scores.items()}
    
    # Winner is denomination with highest average confidence
    winning_label = max(average_scores, key=average_scores.get)
    
    return winning_label, weighted_scores, average_scores

def fragment_voting(fragment_predictions):
    """
    Fragment voting with simplified stability rule
    Returns: (winning_denomination_idx, is_stable, label_counts)
    
    IMPROVEMENT 1: Simplified stability
    Stable if winning denomination gets at least 3 votes
    """
    from collections import Counter
    
    labels = [fp['label'] for fp in fragment_predictions]
    label_counts = Counter(labels)
    
    # Get most common denomination and its count
    winning_label, vote_count = label_counts.most_common(1)[0]
    
    # SIMPLIFIED RULE: Stable if at least 3 votes (removes unique_labels check)
    # Fragments may produce occasional noise predictions, but 3+ agreement is strong
    is_stable = vote_count >= 3
    
    return winning_label, is_stable, label_counts

def confidence_weighted_voting(fragment_predictions):
    """
    IMPROVEMENT 3: Alternative voting method using confidence weights
    
    Groups predictions by denomination and selects based on average confidence
    (not majority voting)
    
    Returns: (winning_denomination_idx, aggregated_confidence, label_counts)
    """
    from collections import Counter
    
    # Group confidences by denomination
    confidence_by_denom = {}
    for fp in fragment_predictions:
        label = fp['label']
        confidence = fp['confidence']
        
        if label not in confidence_by_denom:
            confidence_by_denom[label] = []
        confidence_by_denom[label].append(confidence)
    
    # Compute average confidence for each denomination
    average_confidence = {
        label: np.mean(confs) 
        for label, confs in confidence_by_denom.items()
    }
    
    # Winner: denomination with highest average confidence
    winning_label = max(average_confidence, key=average_confidence.get)
    aggregated_confidence = average_confidence[winning_label]
    
    # Get vote counts for logging
    labels = [fp['label'] for fp in fragment_predictions]
    label_counts = Counter(labels)
    
    return winning_label, aggregated_confidence, label_counts

def compute_fragment_confidence(fragment_predictions, winning_label):
    """
    Compute average confidence only for winning denomination
    """
    winning_confidences = [
        fp['confidence'] for fp in fragment_predictions
        if fp['label'] == winning_label
    ]
    
    if not winning_confidences:
        return 0.0
    
    return np.mean(winning_confidences)

def print_fragment_debug(fragment_predictions, winning_pred, winning_conf, is_stable, class_names, label_counts):
    """Print detailed fragment analysis debug info with voting method comparison"""
    fragment_labels = [class_names[fp['label']] for fp in fragment_predictions]
    fragment_confs = [fp['confidence'] for fp in fragment_predictions]
    
    # Build vote count string
    vote_str = ", ".join([f"₹{class_names[label]}:{count}" for label, count in sorted(label_counts.items(), key=lambda x: -x[1])])
    
    # Calculate average confidence per denomination (for comparison)
    conf_by_denom = {}
    for fp in fragment_predictions:
        label = fp['label']
        conf = fp['confidence']
        if label not in conf_by_denom:
            conf_by_denom[label] = []
        conf_by_denom[label].append(conf)
    
    avg_conf_str = ", ".join([f"₹{class_names[label]}:{np.mean(confs):.3f}" 
                              for label, confs in sorted(conf_by_denom.items(), key=lambda x: -np.mean(x[1]))])
    
    print("\n" + "="*70)
    print("🔥 MODE: FRAGMENT-BASED RECOGNITION (Damage-Robust)")
    print("="*70)
    print(f"Fragments Generated: 3×3 grid (9 overlapping fragments)")
    print(f"Inference Type: BATCH (all 9 fragments in single pass)")
    print("-" * 70)
    print(f"Fragment Predictions: {fragment_labels}")
    print(f"Fragment Confidences: {[f'{c:.3f}' for c in fragment_confs]}")
    print("-" * 70)
    print(f"Vote Distribution: {vote_str}")
    print(f"Average Confidence per Denomination: {avg_conf_str}")
    print(f"Final Prediction (Majority Vote): ₹{class_names[winning_pred]}")
    print(f"Final Aggregated Confidence: {winning_conf:.4f}")
    print("-" * 70)
    if is_stable:
        print(f"✅ STABLE: Winner (₹{class_names[winning_pred]}) has ≥3 votes")
    else:
        print(f"⚠️ UNSTABLE: Winner has <3 votes")
    print("="*70 + "\n")

def speak_result(denomination, confidence, language, is_stable):
    """Generate audio using gTTS with confidence-adaptive feedback"""
    try:
        text, lang = get_adaptive_message(confidence, denomination, language, is_stable)
        
        try:
            # Create audio using gTTS
            tts = gTTS(text=text, lang=lang, slow=False)
            
            # Save to temp file
            temp_file = tempfile.NamedTemporaryFile(suffix='.mp3', delete=False)
            temp_path = temp_file.name
            temp_file.close()
            
            tts.save(temp_path)
            
            # Read and play the audio
            with open(temp_path, 'rb') as f:
                audio_bytes = f.read()
            
            # Play audio in background using HTML audio
            audio_base64 = base64.b64encode(audio_bytes).decode()
            audio_html = f'<audio autoplay><source src="data:audio/mp3;base64,{audio_base64}" type="audio/mpeg"></audio>'
            st.html(audio_html)
            
            # Cleanup
            try:
                os.unlink(temp_path)
            except:
                pass
                
        except Exception as e:
            pass
        
    except Exception as e:
        pass

# Main app
st.title("🪙 Currency Classifier")
st.markdown("Classify Indian currency notes using AI")

session_state = get_session_state()

# Language selection
col1, col2 = st.columns(2)
with col1:
    language = st.radio("Language / भाषा:", ["English", "हिंदी"], horizontal=True)

# Image upload
st.markdown("---")
uploaded_file = st.file_uploader("Upload a currency note image", type=["jpg", "jpeg", "png", "bmp", "gif", "tiff"])

if uploaded_file is not None:
    # Initialize session state for tracking file changes
    if 'current_file_id' not in st.session_state:
        st.session_state.current_file_id = None
    
    # Get unique file ID (using file name + size)
    current_file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    
    # ONLY CLEAR BUFFER IF NEW FILE IS UPLOADED
    if st.session_state.current_file_id != current_file_id:
        session_state = get_session_state()
        session_state['prediction_buffer'].clear()
        st.session_state.current_file_id = current_file_id
    
    # Display the image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    # Make prediction
    if st.button("🔍 Classify Currency", use_container_width=True):
        with st.spinner("Analyzing image..."):
            is_valid, predicted_class, predictions, sorted_indices, processed_img = predict_currency(uploaded_file)
        
        if is_valid and predicted_class is not None:
            denomination = session_state['class_names'][predicted_class]
            raw_confidence = float(predictions[predicted_class])
            
            # ALWAYS ADD TO BUFFER FIRST (for stability tracking)
            add_to_prediction_buffer(denomination, raw_confidence)
            
            # Get majority vote and buffer stability
            buffer_prediction, buffer_is_stable = get_majority_prediction()
            aggregated_confidence = get_aggregated_confidence_for_winning_denom(buffer_prediction)
            
            # IMPROVEMENT 2: Print frame buffer debug info
            denominations_in_buffer = get_prediction_buffer_denominations()
            print("\n" + "-"*50)
            print("FRAME BUFFER DEBUG")
            print("-"*50)
            print(f"Frame Buffer: {denominations_in_buffer}")
            print(f"Unique Labels: {len(set(denominations_in_buffer))}")
            print(f"Buffer Stable: {buffer_is_stable}")
            print("-"*50 + "\n")
            
            # Fragment mode trigger logic
            # Activate fragment mode if either:
            # 1. Raw confidence is too low (< 0.70), OR
            # 2. Buffer predictions are unstable (jumping between denominations)
            use_fragment_mode = (raw_confidence < 0.70) or (not buffer_is_stable)
            
            if use_fragment_mode:
                # ACTIVATE FRAGMENT-BASED RECOGNITION (damage-robust fallback)
                mode_reason = "Low Confidence" if raw_confidence < 0.70 else "Buffer Instability"
                print(f"\n🔥 FRAGMENT MODE ACTIVATED - Reason: {mode_reason}")
                
                # Use the already-processed image
                fragments = fragment_image(processed_img)
                
                # Load model
                model = load_model_func()
                
                # Classify fragments using batch inference
                fragment_predictions = classify_fragments(fragments, model, predictions)
                
                # Get final prediction via fragment voting (majority voting)
                final_pred_idx, frag_is_stable, label_counts = fragment_voting(fragment_predictions)
                final_pred_denom = session_state['class_names'][final_pred_idx]
                final_pred_conf = compute_fragment_confidence(fragment_predictions, final_pred_idx)
                
                # IMPROVEMENT 1: Minimum confidence floor for fragment results (0.60 threshold)
                if final_pred_conf < 0.60:
                    final_pred_conf_too_low = True
                    frag_is_stable = False  # Treat as unstable
                else:
                    final_pred_conf_too_low = False
                
                # Print detailed debug info with mode and method used
                print_fragment_debug(fragment_predictions, final_pred_idx, final_pred_conf, 
                                    frag_is_stable, session_state['class_names'], label_counts)
                print(f"Voting Method Used: MAJORITY VOTING")
                print(f"Fragment Confidence Floor Check: {'REJECTED (< 0.60)' if final_pred_conf_too_low else 'ACCEPTED (≥ 0.60)'}")
                
                # Use fragment results
                final_prediction = final_pred_denom
                final_confidence = final_pred_conf
                final_is_stable = frag_is_stable
                use_fragment_for_display = True
            else:
                # NORMAL MODE (high confidence + stable buffer)
                use_fragment_for_display = False
                
                # Print debug info
                print_debug_info(denomination, raw_confidence, buffer_prediction, buffer_is_stable)
                print(f"Mode: NORMAL (Multi-Frame Buffering)")
                print(f"Voting Method Used: MAJORITY VOTING")
                
                # Use buffer results
                final_prediction = buffer_prediction
                final_confidence = aggregated_confidence
                final_is_stable = buffer_is_stable
            
            # Display result
            st.markdown("---")
            st.markdown("### ✅ Classification Result")
            
            if use_fragment_for_display:
                st.info("🔥 Fragment Mode - Using 3×3 grid voting for robust recognition")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Raw Prediction", f"₹{denomination}")
            with col2:
                if use_fragment_for_display:
                    st.metric("Mode", "🔥 Fragment")
                else:
                    st.metric("Mode", "⚙️ Normal")
            with col3:
                stability_text = "✅ Stable" if final_is_stable else "⚠️ Unstable"
                st.metric("Status", stability_text)
            
            # Show confidence metrics
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Raw Confidence", f"{raw_confidence*100:.2f}%")
            with col2:
                st.metric("Final Confidence", f"{final_confidence*100:.2f}%")
            
            # Show top 3 predictions
            st.markdown("### Top Predictions")
            top_3_indices = sorted_indices[:3]
            
            prediction_data = []
            for idx in top_3_indices:
                conf_value = float(predictions[idx])
                prediction_data.append({
                    "Denomination": f"₹{session_state['class_names'][idx]}",
                    "Confidence": f"{conf_value*100:.2f}%"
                })
            
            st.table(prediction_data)
            
            # Play audio with adaptive feedback
            # final_prediction is denomination string, final_confidence is already aggregated
            speak_result(final_prediction, final_confidence, language, final_is_stable)
            
        else:
            st.markdown("---")
            st.error("❌ Unable to make a confident prediction. Please ensure you're using a clear image of an Indian currency note.")
else:
    st.info("👆 Upload an image to get started!")
