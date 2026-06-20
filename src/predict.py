def make_prediction(model, sample):

    prediction = model.predict([sample])

    return prediction[0]