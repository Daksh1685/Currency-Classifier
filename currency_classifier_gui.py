import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
import tensorflow as tf
import numpy as np
from pathlib import Path
import os
import tempfile
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import threading
from gtts import gTTS
import pygame

class CurrencyClassifierGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Currency Classifier")
        self.root.geometry("700x750")
        
        # Initialize audio with higher volume
        pygame.mixer.init()
        pygame.mixer.music.set_volume(1.0)
        
        # Enhanced prediction buffer with denomination + confidence history
        self.prediction_buffer = []
        self.max_buffer_size = 5
        
        # Configure style for a more minimal look
        style = ttk.Style()
        style.configure('Browse.TButton', font=('Segoe UI', 10))
        style.configure('TLabelframe', borderwidth=1)  # Thinner borders
        style.configure('TLabelframe.Label', font=('Segoe UI', 10), padding=5)
        style.configure('Result.TLabel', font=('Segoe UI', 11, 'bold'))
        style.configure('Info.TLabel', font=('Segoe UI', 9))
        style.configure('Clean.TRadiobutton', font=('Segoe UI', 9))
        style.configure('TProgressbar', thickness=6)  # Thinner progress bar
        
        # Configure Treeview for a cleaner look
        style.configure('Treeview', rowheight=25, font=('Segoe UI', 9))
        style.configure('Treeview.Heading', font=('Segoe UI', 9, 'bold'))
        
        # Background color
        self.root.configure(bg='#ffffff')
        
        # Hindi number mapping
        self.hindi_numbers = {
            '10': 'दस',
            '20': 'बीस',
            '50': 'पचास',
            '100': 'सौ',
            '200': 'दो सौ',
            '500': 'पाँच सौ'
        }
        
        # Language preference (default to English)
        self.language = tk.StringVar(value="English")
        
        # Load the model
        self.load_model()
        
        # Create GUI elements
        self.create_widgets()
        
    def load_model(self):
        """Load the trained model"""
        self.model = load_model('best_currency_classifier.h5')
        self.image_size = 224
        self.class_names = ['10', '20', '50', '100', '200', '500']
        
    def create_widgets(self):
        """Create GUI widgets"""
        # Main frame with minimal padding
        main_frame = ttk.Frame(self.root, padding="15")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        
        # Language selection section
        top_frame = ttk.Frame(main_frame)
        top_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 15))
        
        # Language selection - minimal design
        lang_label = ttk.Label(top_frame, text="Language:", style='Info.TLabel')
        lang_label.grid(row=0, column=0, padx=(0, 10))
        
        # Language radio buttons
        ttk.Radiobutton(top_frame, text="English", variable=self.language,
                       value="English", style='Clean.TRadiobutton').grid(row=0, column=1, padx=10)
        ttk.Radiobutton(top_frame, text="हिंदी", variable=self.language,
                       value="Hindi", style='Clean.TRadiobutton').grid(row=0, column=2, padx=10)
        
        # Image section
        image_frame = ttk.Frame(main_frame)
        image_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=10)
        
        # Create a frame for the image with subtle border
        image_container = ttk.Frame(image_frame, borderwidth=1, relief="solid", width=350, height=250)
        image_container.grid(row=0, column=0, pady=(0, 10))
        image_container.grid_propagate(False)
        
        # Image display area with placeholder text
        self.image_label = ttk.Label(image_container, text="Click Browse to select an image")
        self.image_label.place(relx=0.5, rely=0.5, anchor="center")
        
        # Browse button - minimal style
        browse_button = ttk.Button(image_frame, text="Browse Image", 
                                 command=self.browse_image, style='Browse.TButton', width=20)
        browse_button.grid(row=1, column=0, pady=10)
        
        # Results section - minimal design
        results_frame = ttk.Frame(main_frame)
        results_frame.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=5)
        
        # Progress bar - clean look
        self.progress_var = tk.DoubleVar()
        self.progress = ttk.Progressbar(results_frame, length=350, mode='determinate', 
                                      variable=self.progress_var)
        self.progress.grid(row=0, column=0, pady=(0, 15))
        
        # Prediction results - no frame, just labels
        result_container = ttk.Frame(results_frame)
        result_container.grid(row=1, column=0, pady=(0, 15))
        
        # Center-aligned prediction labels
        self.prediction_label = ttk.Label(result_container, text="", style='Result.TLabel')
        self.prediction_label.grid(row=0, column=0, pady=3)
        
        self.confidence_label = ttk.Label(result_container, text="", style='Info.TLabel')
        self.confidence_label.grid(row=1, column=0, pady=3)
        
        # Simplified table frame
        table_container = ttk.Frame(results_frame)
        table_container.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Clean, minimal treeview
        self.tree = ttk.Treeview(table_container, columns=('Denomination', 'Confidence'), 
                                height=3, style="Treeview", show='headings')
        self.tree.heading('Denomination', text='Denomination')
        self.tree.heading('Confidence', text='Confidence')
        self.tree.column('Denomination', anchor=tk.CENTER, width=175)
        self.tree.column('Confidence', anchor=tk.CENTER, width=175)
        self.tree.grid(row=0, column=0, pady=5)
        
    def browse_image(self):
        """Open file dialog to choose an image"""
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif *.tiff")]
        )
        
        if file_path:
            # CLEAR BUFFER WHEN NEW IMAGE IS BROWSED
            self.prediction_buffer.clear()
            self.load_and_predict(file_path)
    
    def load_and_predict(self, image_path):
        """Load image and make prediction"""
        # Load and display image
        image = Image.open(image_path)
        # Resize image for display while maintaining aspect ratio
        display_size = (300, 300)
        image.thumbnail(display_size, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=photo)
        self.image_label.image = photo
        
        # Start prediction in a separate thread
        thread = threading.Thread(target=self.predict_image, args=(image_path,))
        thread.daemon = True
        thread.start()
    
    def analyze_image_features(self, img_array):
        """Analyze image features to detect if it matches Indian currency characteristics"""
        # Convert to float32 for calculations
        img = img_array.astype(np.float32)
        
        # Calculate color statistics
        mean_color = np.mean(img, axis=(0, 1))
        color_std = np.std(img, axis=(0, 1))
        
        # Indian currency notes have specific color patterns and variations
        # These thresholds are based on typical Indian currency characteristics
        color_variation = np.mean(color_std)
        is_color_valid = 0.15 <= color_variation <= 0.45
        
        # Check if the image has enough detail/texture (Indian notes have distinct patterns)
        detail_level = np.mean(np.abs(np.diff(img, axis=0))) + np.mean(np.abs(np.diff(img, axis=1)))
        has_enough_detail = detail_level > 0.1
        
        return is_color_valid and has_enough_detail

    def preprocess_image(self, img_array):
        """Enhanced preprocessing for Indian currency notes"""
        # Convert to float32 for better precision
        img = img_array.astype(np.float32)
        
        # Normalize to [0, 1]
        img = img / 255.0
        
        # Apply adaptive histogram equalization for better contrast
        for channel in range(3):
            img_channel = img[:, :, channel]
            p2, p98 = np.percentile(img_channel, (2, 98))
            img[:, :, channel] = np.clip(img_channel, p2, p98)
            img[:, :, channel] = (img_channel - p2) / (p98 - p2 + 1e-7)
        
        # Ensure values are in [0, 1]
        img = np.clip(img, 0, 1)
        
        return img

    def predict_image(self, image_path):
        """Make prediction on the image"""
        try:
            # Update progress bar
            self.progress_var.set(0)
            self.root.update_idletasks()
            
            # Load and preprocess image
            img = load_img(image_path, target_size=(self.image_size, self.image_size))
            img_array = img_to_array(img)
            
            # Apply enhanced preprocessing
            processed_img = self.preprocess_image(img_array)
            
            # Store processed image for fragment mode if needed
            self.current_processed_image = processed_img.copy()
            
            img_array = np.expand_dims(processed_img, axis=0)
            
            self.progress_var.set(50)
            self.root.update_idletasks()
            
            # Get prediction
            predictions = self.model.predict(img_array)
            predicted_class = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class]
            
            # Get top 2 predictions and their difference
            top_2_indices = np.argsort(predictions[0])[-2:]
            top_2_confidence = predictions[0][top_2_indices]
            confidence_diff = top_2_confidence[1] - top_2_confidence[0]
            
            self.progress_var.set(100)
            self.root.update_idletasks()
            
            # Update GUI with results
            self.root.after(0, self.update_results, predicted_class, confidence, predictions[0])
            
        except Exception as e:
            self.root.after(0, self.show_error, str(e))
    
    def update_results(self, predicted_class, confidence, predictions):
        """Update GUI with prediction results"""
        # Clear previous entries in the tree
        for item in self.tree.get_children():
            self.tree.delete(item)

        # Get sorted predictions and indices
        sorted_indices = np.argsort(predictions)[::-1]
        sorted_predictions = predictions[sorted_indices]

        # Get denominations for top predictions
        top_denom = int(self.class_names[sorted_indices[0]])
        second_denom = int(self.class_names[sorted_indices[1]])

        # Define denomination groups and thresholds
        LOW_DENOMS = set()  # No low denominations anymore
        MID_DENOMS = {10, 20, 50}
        HIGH_DENOMS = {100, 200, 500}
        
        # Confidence thresholds for different denomination groups
        HIGH_VALUE_THRESHOLD = 0.40
        MID_VALUE_THRESHOLD = 0.35
        LOW_VALUE_THRESHOLD = 0.30
        
        # Determine which group the prediction falls into
        is_low_value_pred = top_denom in LOW_DENOMS
        is_mid_value_pred = top_denom in MID_DENOMS
        is_high_value_pred = top_denom in HIGH_DENOMS
        
        # Special handling for low-value notes (1, 2, 5)
        if is_low_value_pred:
            # Check if top two predictions are both low-value notes
            both_low_value = second_denom in LOW_DENOMS
            
            if both_low_value:
                # If comparing between 1, 2, 5 rupee notes
                confidence_threshold = LOW_VALUE_THRESHOLD
                diff_threshold = 0.10  # Need only 10% difference
                
                # Additional check for 5 rupee notes
                if top_denom == 5 and sorted_predictions[0] > 0.45:
                    diff_threshold = 0.08  # Even more lenient for ₹5 with good confidence
            else:
                confidence_threshold = LOW_VALUE_THRESHOLD
                diff_threshold = 0.15
        
        # Handle mid-value notes (10, 20, 50)
        elif is_mid_value_pred:
            confidence_threshold = MID_VALUE_THRESHOLD
            diff_threshold = 0.12
            
        # Handle high-value notes (100, 200, 500)
        else:
            both_high_value = second_denom in HIGH_DENOMS
            confidence_threshold = HIGH_VALUE_THRESHOLD
            
            if both_high_value:
                diff_threshold = 0.10
            else:
                diff_threshold = 0.15
                
            # Special case for 500 notes
            if top_denom == 500 and sorted_predictions[0] > 0.50:
                diff_threshold = 0.08
            
        # Calculate the difference between top predictions
        top_2_diff = sorted_predictions[0] - sorted_predictions[1]
        
        # Validation checks
        confidence_check = sorted_predictions[0] >= confidence_threshold
        difference_check = top_2_diff >= diff_threshold
        
        # Additional checks for confidence levels
        very_high_confidence = sorted_predictions[0] > 0.75
        good_confidence = sorted_predictions[0] > 0.45
        
        # Calculate the difference between top predictions
        top_2_diff = sorted_predictions[0] - sorted_predictions[1]
        
        # Decision making with special handling for ₹5 notes
        if very_high_confidence:
            # If we're very confident, accept the prediction
            is_valid = True
        elif good_confidence and top_denom == 5:
            # Special case for ₹5 notes with good confidence
            is_valid = top_2_diff >= 0.08  # Very lenient difference check for ₹5
        elif good_confidence and is_low_value_pred:
            # For low-value notes with good confidence
            is_valid = top_2_diff >= diff_threshold
        else:
            # Standard validation
            is_valid = sorted_predictions[0] >= confidence_threshold and top_2_diff >= diff_threshold
        
        if not is_valid:
            # Invalid prediction
            self.prediction_label.configure(text="Uncertain Prediction")
            detail_text = "Unable to make a confident prediction.\n"
            if not confidence_check:
                detail_text += f"Confidence too low: {sorted_predictions[0]:.2%}\n"
            if not difference_check:
                detail_text += f"Distinction too low: {top_2_diff:.2%}\n"
            detail_text += "\nPlease ensure you're using a clear image of an Indian currency note."
            self.confidence_label.configure(text=detail_text)
        else:
            # Valid prediction
            denomination = self.class_names[predicted_class]
            raw_confidence = float(confidence)
            
            # ALWAYS ADD TO BUFFER FIRST (for stability tracking)
            self.add_to_prediction_buffer(denomination, raw_confidence)
            
            # Get majority vote and buffer stability
            buffer_prediction, buffer_is_stable = self.get_majority_prediction()
            aggregated_confidence = self.get_aggregated_confidence_for_winning_denom(buffer_prediction)
            
            # IMPROVEMENT 2: Print frame buffer debug info
            denominations_in_buffer = self.get_prediction_buffer_denominations()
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
            use_fragment_mode = (raw_confidence < 0.70 or not buffer_is_stable) and hasattr(self, 'current_processed_image')
            
            if use_fragment_mode:
                # FRAGMENT MODE: Activate damage-robust recognition
                mode_reason = "Low Confidence" if raw_confidence < 0.70 else "Buffer Instability"
                print(f"\n🔥 FRAGMENT MODE ACTIVATED - Reason: {mode_reason}")
                
                # Fragment the image into 3x3 overlapping grid
                fragments = self.fragment_image(self.current_processed_image, grid_size=3)
                
                # Classify all fragments using batch inference
                fragment_predictions = self.classify_fragments(fragments, self.model, predictions)
                
                # Do majority voting on fragments
                fragment_final_pred, fragment_is_stable, label_counts = self.fragment_voting(fragment_predictions)
                
                # Compute aggregated confidence for winning fragment
                fragment_aggregated_conf = self.compute_fragment_confidence(
                    fragment_predictions, 
                    fragment_final_pred
                )
                
                # IMPROVEMENT 1: Confidence floor check for fragment results
                # Reject fragments if confidence is too low (< 0.60)
                if fragment_aggregated_conf < 0.60:
                    fragment_is_stable = False  # Treat as unstable
                    confidence_floor_status = "REJECTED (< 0.60)"
                else:
                    confidence_floor_status = "ACCEPTED (≥ 0.60)"
                print(f"Fragment Confidence Floor Check: {confidence_floor_status}")
                
                # Print detailed debug info
                self.print_fragment_debug(fragment_predictions, fragment_final_pred, fragment_aggregated_conf, fragment_is_stable, label_counts)
                print(f"Voting Method Used: MAJORITY VOTING")
                
                # Use fragment results as final prediction
                final_prediction = self.class_names[fragment_final_pred]
                final_confidence = fragment_aggregated_conf
                final_is_stable = fragment_is_stable
                
                # Update GUI with fragment mode indicator
                self.prediction_label.configure(text=f"🔥 Fragment Mode: ₹{final_prediction}")
                status_text = "✅ STABLE" if final_is_stable else "⚠️ UNSTABLE"
                confidence_text = f"Fragment Voting: {final_confidence:.2%} | {status_text}"
                self.confidence_label.configure(text=confidence_text)
                
                # Speak the fragment result
                self.speak_result_with_confidence(final_prediction, final_confidence, final_is_stable)
                
            else:
                # NORMAL MODE: Use multi-frame buffering
                print(f"Mode: NORMAL (Multi-Frame Buffering)")
                print(f"Voting Method Used: MAJORITY VOTING")
                
                # Print debug information
                self.print_debug_info(denomination, raw_confidence, buffer_prediction, buffer_is_stable)
                
                # Update GUI with results
                self.prediction_label.configure(text=f"Predicted: ₹{denomination} → Voted: ₹{buffer_prediction}")
                
                # Display confidence and stability
                status_text = "✅ STABLE" if buffer_is_stable else "⚠️ UNSTABLE"
                confidence_text = f"Raw: {raw_confidence:.2%} | Agg: {aggregated_confidence:.2%} | {status_text}"
                self.confidence_label.configure(text=confidence_text)
                
                # Speak the result with voting and stability
                self.speak_result_with_confidence(buffer_prediction, aggregated_confidence, buffer_is_stable)
            
        # Show top 3 predictions in the tree
        for i, idx in enumerate(sorted_indices[:3]):
            self.tree.insert('', i, values=(
                f"₹{self.class_names[idx]}", 
                f"{predictions[idx]:.2%}"
            ))
        
        # Show top 3 predictions
        top_3_indices = np.argsort(predictions)[-3:][::-1]
        for i, idx in enumerate(top_3_indices):
            self.tree.insert('', i, values=(f"₹{self.class_names[idx]}", f"{predictions[idx]:.2%}"))
    
    def show_error(self, error_message):
        """Show error message"""
        self.prediction_label.configure(text="Error!")
        self.confidence_label.configure(text=error_message)
        
    def show_invalid_currency(self):
        """Show message for non-Indian currency"""
        self.prediction_label.configure(text="Not an Indian Currency Note!")
        self.confidence_label.configure(text="Please use only Indian currency notes for classification")
        # Clear previous entries in the tree
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.progress_var.set(100)
    
    def add_to_prediction_buffer(self, denomination, confidence):
        """Add prediction to buffer"""
        prediction_entry = {
            "label": denomination,
            "confidence": confidence
        }
        
        self.prediction_buffer.append(prediction_entry)
        
        # Keep buffer size limited
        if len(self.prediction_buffer) > self.max_buffer_size:
            self.prediction_buffer.pop(0)
    
    def get_prediction_buffer_denominations(self):
        """Get list of denominations from buffer"""
        return [entry['label'] for entry in self.prediction_buffer]
    
    def get_majority_prediction(self):
        """
        Determine final denomination using majority voting
        Returns: (winning_denomination, is_stable)
        """
        if not self.prediction_buffer:
            return None, False
        
        # Count occurrences of each denomination
        from collections import Counter
        denominations = self.get_prediction_buffer_denominations()
        denomination_counts = Counter(denominations)
        
        # Get the most common denomination
        most_common_denom, count = denomination_counts.most_common(1)[0]
        
        # Check stability: if more than 2 different denominations, it's unstable
        unique_denoms = len(denomination_counts)
        is_stable = unique_denoms <= 2
        
        return most_common_denom, is_stable
    
    def get_aggregated_confidence_for_winning_denom(self, winning_denom):
        """Compute average confidence only for the winning denomination"""
        winning_confidences = [
            entry['confidence'] for entry in self.prediction_buffer
            if entry['label'] == winning_denom
        ]
        
        if not winning_confidences:
            return 0.0
        
        return np.mean(winning_confidences)
    
    def print_debug_info(self, raw_pred, raw_conf, winning_pred, is_stable):
        """Print debug information to console"""
        denominations_in_buffer = self.get_prediction_buffer_denominations()
        aggregated_conf = self.get_aggregated_confidence_for_winning_denom(winning_pred)
        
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
    
    def fragment_image(self, img_array, grid_size=3, overlap_ratio=0.25):
        """
        Divide image into 3x3 overlapping grid (9 fragments)
        Input: 224x224x3 image array
        overlap_ratio: Amount of overlap between fragments (0.25 = 25%)
        Returns: List of 9 fragments (224x224x3 each)
        """
        h, w = img_array.shape[:2]
        
        # Calculate fragment size with overlap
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
    
    def classify_fragments(self, fragments, model, predictions_raw):
        """
        Classify all fragments using BATCH INFERENCE for better performance
        All 9 fragments processed simultaneously instead of sequentially
        Returns: List of dicts with label, confidence, probabilities
        """
        # Stack all fragments into batch (9, 224, 224, 3)
        batch = np.stack([f.astype(np.float32) for f in fragments], axis=0)
        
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
    
    def confidence_weighted_voting(self, fragment_predictions):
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
    
    def fragment_voting(self, fragment_predictions):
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
        is_stable = vote_count >= 3
        
        return winning_label, is_stable, label_counts
    
    def confidence_weighted_voting(self, fragment_predictions):
        """
        IMPROVEMENT 3: Alternative voting method using confidence weights
        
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
        
        # Winner: highest average confidence
        average_confidence = {
            label: np.mean(confs) 
            for label, confs in confidence_by_denom.items()
        }
        
        winning_label = max(average_confidence, key=average_confidence.get)
        aggregated_confidence = average_confidence[winning_label]
        
        labels = [fp['label'] for fp in fragment_predictions]
        label_counts = Counter(labels)
        
        return winning_label, aggregated_confidence, label_counts
    
    def compute_fragment_confidence(self, fragment_predictions, winning_label):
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
    
    def print_fragment_debug(self, fragment_predictions, winning_pred, winning_conf, is_stable, label_counts=None):
        """Print detailed fragment analysis debug info with all metrics"""
        fragment_labels = [self.class_names[fp['label']] for fp in fragment_predictions]
        fragment_confs = [fp['confidence'] for fp in fragment_predictions]
        
        # Calculate label counts if not provided
        if label_counts is None:
            from collections import Counter
            labels = [fp['label'] for fp in fragment_predictions]
            label_counts = Counter(labels)
        
        # Build vote count string
        vote_str = ", ".join([f"₹{self.class_names[label]}:{count}" for label, count in sorted(label_counts.items(), key=lambda x: -x[1])])
        
        # Calculate average confidence per denomination
        conf_by_denom = {}
        for fp in fragment_predictions:
            label = fp['label']
            conf = fp['confidence']
            if label not in conf_by_denom:
                conf_by_denom[label] = []
            conf_by_denom[label].append(conf)
        
        avg_conf_str = ", ".join([f"₹{self.class_names[label]}:{np.mean(confs):.3f}" 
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
        print(f"Final Prediction (Majority Vote): ₹{self.class_names[winning_pred]}")
        print(f"Final Aggregated Confidence: {winning_conf:.4f}")
        print("-" * 70)
        if is_stable:
            print(f"✅ STABLE: Winner (₹{self.class_names[winning_pred]}) has ≥3 votes")
        else:
            print(f"⚠️ UNSTABLE: Winner has <3 votes")
        print("="*70 + "\n")
        
    def get_adaptive_message(self, confidence, denomination, is_stable):
        """Generate adaptive message based on aggregated confidence and stability"""
        # Check stability first
        if not is_stable:
            if self.language.get() == "English":
                text = "Prediction unstable. Please hold the note steady and try again."
                lang = 'en'
            else:  # Hindi
                text = "भविष्यवाणी अस्थिर है। कृपया नोट को स्थिर रखें और दोबारा कोशिश करें।"
                lang = 'hi'
            return text, lang
        
        if self.language.get() == "English":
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
            hindi_number = self.hindi_numbers[denomination]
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
        
    def speak_result(self, denomination):
        """Legacy method - kept for compatibility"""
        pass
        
    def speak_result_with_confidence(self, denomination, confidence, is_stable):
        """Speak with multi-frame aggregated confidence and stability detection"""
        text, lang = self.get_adaptive_message(confidence, denomination, is_stable)
            
        try:
            # Create and save audio with higher quality
            tts = gTTS(text=text, lang=lang)
            
            # Save and play the audio
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3', mode='w+b')
            temp_filename = temp_file.name
            temp_file.close()
            
            # Save audio to temporary file
            tts.save(temp_filename)
            
            def cleanup_audio():
                try:
                    if pygame.mixer.music.get_busy():
                        pygame.mixer.music.stop()
                    pygame.mixer.music.unload()
                except:
                    pass
                try:
                    os.unlink(temp_filename)
                except:
                    pass

            def play_audio():
                try:
                    # Reinitialize mixer if needed
                    if not pygame.mixer.get_init():
                        pygame.mixer.init()
                    
                    # Stop any playing audio first
                    if pygame.mixer.music.get_busy():
                        pygame.mixer.music.stop()
                    
                    # Load and play at higher volume
                    pygame.mixer.music.load(temp_filename)
                    pygame.mixer.music.set_volume(1.0)
                    pygame.mixer.music.play()
                    
                    # Schedule cleanup after playing (longer delay for longer message)
                    self.root.after(8000, cleanup_audio)
                except Exception as e:
                    print(f"Playback error: {e}")
                    cleanup_audio()
            
            # Add delay to ensure file is fully written and ready
            self.root.after(200, play_audio)
        except Exception as e:
            print(f"Audio error: {e}")

def main():
    root = tk.Tk()
    app = CurrencyClassifierGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()