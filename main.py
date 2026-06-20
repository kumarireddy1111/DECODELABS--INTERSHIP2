from src.load_data import load_dataset
from src.train_model import train_model
from src.predict import make_prediction
def main():

    data = load_dataset()
    print("\n===== DATASET PREVIEW =====\n")
    print(data.head())

    model, accuracy = train_model(data)

    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

    sample = [5.1, 3.5, 1.4, 0.2]

    result = make_prediction(model, sample)

    print("\nPrediction for sample:")
    print(sample)

    print("\nPredicted Class:")
    print(result)


if __name__ == "__main__":
    main()