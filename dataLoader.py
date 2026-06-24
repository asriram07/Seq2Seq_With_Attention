def loadData(paths):
    if(paths==[]):
        paths = [
            "qa_train.txt",
            "qa_val.txt"
        ]
    files_data = []
    for path in paths:
        with open(path, "r") as file:
            for line in file:
                line = line.strip()
                files_data.append(line.split("\t"))
    return files_data

def word2idx(data):
    wordMap = {}
    wordMap["<PAD>"] = 0
    wordMap["<START>"] = 1
    wordMap["<END>"] = 2
    wordMap["<UNK>"] = 3
    counter = 4
    for question, answer in data:
        temp_words = question.split() + answer.split()
        for word in temp_words:
            if word not in wordMap:
                wordMap[word] = counter
                counter+=1
    return wordMap
def idx2Word(wordMap):
    indexMap = {}
    for key, value in wordMap.items():
        indexMap[value] = key
    return indexMap
            


### Testing the functions

paths = [
    "qa_train.txt",
    "qa_val.txt"
]
# print(loadData(paths=paths)[0])
# data = loadData(paths=paths)
# print(word2idx(data))
# print(idx2Word(word2idx(loadData(paths=paths))))