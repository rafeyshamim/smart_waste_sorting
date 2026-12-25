"""
Measure the trained model on the images that were held back from training
"""
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from predict import CLASSES, WasteClassifier
from train_model import load_dataset, split_dataset

def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    splits = split_dataset(*load_dataset())
    classifier = WasteClassifier()
    
    for name, paths, labels in (('Train', splits[0], splits[3]),
                                ('Validation', splits[1], splits[4]),
                                ('Test', splits[2], splits[5])):
        predicted = [CLASSES.index(classifier.predict(path)['class']) for path in paths]
        print(f'{name}: {len(paths)} images, accuracy {accuracy_score(labels, predicted):.1%}')
    
    # The last round was the test set
    print(classification_report(labels, predicted, target_names=CLASSES, digits=3))
    print('Confusion matrix (rows: true class, columns: predicted class)')
    print(confusion_matrix(labels, predicted))

if __name__ == '__main__':
    main()
