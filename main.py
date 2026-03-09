import logging

from src.data import clean_data, load_data, prepare_features, split_data
from src.evaluation import evaluate, show_sample_predictions
from src.pipeline import build_pipeline, predict, train_model


logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s', datefmt='%H:%M:%S',)


def main():

    logging.info('========================')
    logging.info('🟢 STARTING PIPELINE 🟢')
    logging.info('========================\n')
    
    df = load_data()
    df = clean_data(df)
    
    X, y, label_encoder = prepare_features(df)
    
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    model = build_pipeline() 
    model = train_model(model, X_train, y_train)
    
    y_pred = predict(model, X_test)
    
    evaluate(y_test, y_pred, label_encoder)
    show_sample_predictions(X_test, y_test, y_pred, label_encoder)

    print('\n😎😎 Execution completed successfully 😎😎')

if __name__ == "__main__":
    main()