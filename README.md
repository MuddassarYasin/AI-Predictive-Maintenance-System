# AI-Based Predictive Maintenance System

## Project
AI-Based Predictive Maintenance and Intelligent
Machine Health Monitoring System

## Objective
Predict whether an industrial machine is operating
normally or may experience failure within 24 hours.

## Machine Types
- CNC
- Pump
- Compressor
- Robotic Arm

## Algorithm
Balanced Decision Tree Classifier

## Input Features
1. vibration_rms
2. temperature_motor
3. current_phase_avg
4. pressure_level
5. rpm
6. ambient_temp
7. hours_since_maintenance
8. machine_type
9. operating_mode

## Model Performance (Held-Out Test Set)
- Accuracy: 95.27%
- Precision: 64.99%
- Recall: 85.33%
- F1 Score: 73.78%
- Test Records: 5,240

## Project Files
- streamlit_app.py : Interactive dashboard
- predictive_maintenance_final_model.pkl : Model
- feature_schema.json : Input configuration
- requirements.txt : Python dependencies

## Python Version Used
Python 3.13.18

## How to Run

Install dependencies:

    pip install -r requirements.txt

Start the dashboard:

    streamlit run streamlit_app.py

## Model Output
- Class 0: Normal Operation
- Class 1: Possible Failure Within 24 Hours

Decision threshold: 0.50

## Limitations
The model was developed using a synthetic industrial
machine dataset.

It has not been validated on real industrial equipment.

The model-estimated failure scores should not be
interpreted as calibrated real-world probabilities.

The dashboard is a research and educational prototype.
