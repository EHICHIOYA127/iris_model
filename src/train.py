#   Preparing the data

from sklearn.datasets import load_iris
iris = load_iris()
X_test = iris.data     # (150, 4)
y = iris.target   #(150,)
print(iris.feature_names, iris.target_names)


iris.data

iris.target

#   Spliting the data into training and testing 

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


print(X_test)


print(y_test)

X_train.shape

y_test.shape

y_train


#   Preparing the data for modelling using decision tree classifier

from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier(random_state=42)


#   Training the model

model.fit(X_train, y_train)


#   Making predictions

y_pred = model.predict(X_test)

print("predictions:", y_pred[:10])
print("true labels:", y_test[:10])


#   Evaluating the model to see how well the model has performed

from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

 
 #   Confusion matrix

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred, labels = [0,1,2])
print("confusion matrix:")
print(cm)


from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
y_test = [1, 0, 2, 1, 1, 0, 1, 2, 1, 1]
y_pred = [1, 0, 2, 1, 1, 0, 1, 2, 1, 1]
cm = confusion_matrix(y_test, y_pred)
cmd = ConfusionMatrixDisplay(cm, display_labels=['setosa', 'versicolor','virginica'])
cmd.plot().figure_.savefig('confusion_matrix.png')


#   Saving with joblib

import joblib
joblib.dump(model, "model_joblib")
['model_joblib']
 
moj=joblib.load("model_joblib")


moj.predict(X_test)