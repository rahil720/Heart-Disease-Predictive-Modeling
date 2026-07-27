from sklearn.pipeline import Pipeline

def train_model(model, X_train, y_train):
    """
    Train a machine learning model.

    Parameters:
        model : sklearn Pipeline or Model
        X_train : Training features
        y_train : Training target

    Returns:
        Trained model
    """

    model.fit(X_train, y_train)
    return model