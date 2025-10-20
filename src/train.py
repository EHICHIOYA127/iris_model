# python iris_model.ipynb.txt -n


from sklearn.datasets import load_iris
iris = load_iris()
x = iris.data     # (150, 4)
y = iris.target   #(150,)
print(iris.feature_names, iris.target_names)



iris.data



iris.target



from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)



print(x_test)


print(y_test)




x_train.shape


y_test.shape


y_train



from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier(random_state=42)



model.fit(x_train, y_train)


y_pred = model.predict(x_test)


print("predictions:", y_pred[:10])
print("true labels:", y_test[:10])


from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)



from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred, labels = [0,1,2])
print("confusion matrix:")
print(cm)