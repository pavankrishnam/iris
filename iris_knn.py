from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

def main():
    # Load the dataset 
    iris = load_iris()
    X = iris.data
    y = iris.target

    # Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=7)
    
    # Implement KNN
    knn = KNeighborsClassifier(n_neighbors=1)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)

    # Show correct predictions
    print("Correct predictions:")
    for i in range(len(y_test)):
        if y_pred[i] == y_test[i]:
            print(f"Index {i}: Predicted = {iris.target_names[y_pred[i]]}, Actual = {iris.target_names[y_test[i]]}")

    # Show wrong predictions
    print("\nWrong predictions:")
    wrong_preds = False
    for i in range(len(y_test)):
        if y_pred[i] != y_test[i]:
            wrong_preds = True
            print(f"Index {i}: Predicted = {iris.target_names[y_pred[i]]}, Actual = {iris.target_names[y_test[i]]}")

    if not wrong_preds:
        print("No wrong predictions! The model predicted everything correctly.")

if __name__ == "__main__":
    main()
