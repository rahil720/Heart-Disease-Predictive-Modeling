import joblib
import os


def save_model(model, model_path):
    """
    Save a trained machine learning model.

    Parameters:
        model : Trained model
        model_path : Path to save the model
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Model saved successfully at: {model_path}")


def load_model(model_path):
    """
    Load a saved machine learning model.

    Parameters:
        model_path : Path of saved model

    Returns:
        Loaded model
    """
    model = joblib.load(model_path)
    print("Model loaded successfully.")
    return model