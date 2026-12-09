import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--load", action="store_true")
    args = parser.parse_args()

    if args.prepare or args.train or args.save or args.evaluate or args.predict:
        x_train, x_test, y_train, y_test = prepare_data()

    if args.prepare:
        print(f"Data prepared. Train: {len(y_train)}, test: {len(y_test)}")

    if args.train or args.save:
        save_model(train_model(x_train, y_train))

    if args.evaluate:
        evaluate_model(load_model(), x_test, y_test)

    if args.predict:
        print(f"First 5 predictions: {predict(x_test[:5])}")

    if args.load:
        load_model()


if __name__ == "__main__":
    main()
