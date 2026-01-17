import gradio as gr
import pickle
import numpy as np

# Load the model
with open('best_eeg_model.pkl', 'rb') as f:
    model = pickle.load(f)

def predict_eye_state(AF3, AF4, F3, F4, F7, F8, FC5, FC6, T7, T8, P7, P8, O1, O2):
    
    # Create feature array
    features = np.array([AF3, AF4, F3, F4, F7, F8, FC5, FC6, T7, T8, P7, P8, O1, O2])
    
    
    frontal_diff = F3 - F4
    temporal_diff = T7 - T8
    parietal_diff = P7 - P8
    occipital_diff = O1 - O2
    frontal_avg = np.mean([AF3, AF4, F3, F4, F7, F8])
    occipital_avg = np.mean([O1, O2])
    
    # Combine all features
    all_features = np.concatenate([
        features, 
        [frontal_diff, temporal_diff, parietal_diff, occipital_diff, frontal_avg, occipital_avg]
    ])
    
    # Reshape 
    input_data = all_features.reshape(1, -1)
    
    # prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    
    # Format output
    eye_state = " Eyes OPEN" if prediction == 1 else " Eyes CLOSED"
    confidence = f"{max(probability)*100:.2f}%"
    prob_open = f"{probability[1]*100:.2f}%"
    prob_closed = f"{probability[0]*100:.2f}%"
    
    result = f"""
    Prediction: {eye_state}
    Confidence: {confidence}
    
    Detailed Probabilities:
    Eyes Open: {prob_open}
    Eyes Closed: {prob_closed}
    """
    
    return result

# Example EEG readings
examples = [
    [4300, 4280, 4310, 4290, 4305, 4295, 4300, 4285, 4290, 4305, 4295, 4300, 4285, 4290],  # Eyes Open
    [4100, 4120, 4110, 4115, 4105, 4125, 4108, 4118, 4112, 4122, 4115, 4110, 4120, 4118],  # Eyes Closed
    [4250, 4240, 4260, 4255, 4265, 4245, 4250, 4240, 4255, 4265, 4250, 4255, 4245, 4250],  # Borderline
]

# Create Gradio interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        #  EEG Eye State Detection System
        
        This ML model predicts whether eyes are **open** or **closed** based on 14-channel EEG readings 
        using the standard 10-20 electrode placement system.
        
        How to Use:
        1. Enter EEG readings from all 14 channels (typical values: 4000-4500 μV)
        2. Click **Submit** to get the prediction
        """
    )
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("###  Prefrontal Region")
            af3 = gr.Number(label="AF3 (Left)", value=4000)
            af4 = gr.Number(label="AF4 (Right)", value=4000)
            
            gr.Markdown("###  Frontal Region")
            f3 = gr.Number(label="F3 (Left)", value=4200)
            f4 = gr.Number(label="F4 (Right)", value=4200)
            f7 = gr.Number(label="F7 (Temple-Left)", value=4000)
            f8 = gr.Number(label="F8 (Temple-Right)", value=4200)
            
            gr.Markdown("###  Central Region")
            fc5 = gr.Number(label="FC5 (Left)", value=4000)
            fc6 = gr.Number(label="FC6 (Right)", value=4000)
        
        with gr.Column():
            gr.Markdown("###  Temporal Region")
            t7 = gr.Number(label="T7 (Left)", value=4000)
            t8 = gr.Number(label="T8 (Right)", value=4200)
            
            gr.Markdown("###  Parietal Region")
            p7 = gr.Number(label="P7 (Left)", value=4000)
            p8 = gr.Number(label="P8 (Right)", value=4200)
            
            gr.Markdown("###  Occipital Region (Visual)")
            o1 = gr.Number(label="O1 (Left)", value=4000)
            o2 = gr.Number(label="O2 (Right)", value=4000)
    
    with gr.Row():
        submit_btn = gr.Button("Predict Eye State", variant="primary", size="lg")
        clear_btn = gr.ClearButton(
            [af3, af4, f3, f4, f7, f8, fc5, fc6, t7, t8, p7, p8, o1, o2],
            value="🔄 Clear All"
        )
    
    output = gr.Textbox(label=" Prediction Result", lines=8)
    
    submit_btn.click(
        fn=predict_eye_state,
        inputs=[af3, af4, f3, f4, f7, f8, fc5, fc6, t7, t8, p7, p8, o1, o2],
        outputs=output
    )
    
    gr.Markdown("Example EEG Readings")
    gr.Examples(
        examples=examples,
        inputs=[af3, af4, f3, f4, f7, f8, fc5, fc6, t7, t8, p7, p8, o1, o2],
        outputs=output,
        fn=predict_eye_state,
        cache_examples=True
    )
    
    

# Launch the app
if __name__ == "__main__":
    demo.launch(share=True)