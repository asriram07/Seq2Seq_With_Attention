from dataLoader import loadData, word2idx, idx2Word
import torch
from model import model

data = loadData(paths = [
    "qa_train.txt",
    "qa_val.txt"
])
batchSize = 8
word2idxMap = word2idx(data)
print(len(word2idxMap))
idx2WordMap = idx2Word(word2idxMap)

def processData():
    indices = []
    i = 0
    batch_data = []
    for (question, answer) in data:
        question_idx = []
        for word in question.split():
            question_idx.append(word2idxMap.get(word, word2idxMap.get("<UNK>")))
        batch_data.append(question_idx)
        i+=1
        if(i%batchSize==0):
            indices.append(batch_data)
            i = 0
            batch_data = []
    if(i!=0):
        indices.append(batch_data)
    for batch in indices:
        max_len = max([len(b) for b in batch])
        for i in range(len(batch)):
            b = batch[i]
            if(len(b)<max_len):
                batch[i] = batch[i] + [0]*(max_len - len(b))


    return [torch.tensor(batch, dtype=torch.long) for batch in indices]



def predict(data):
    output = model(data)
    print(output.shape)

tensor_data = (processData())
print(len(tensor_data))
for i in range(len(tensor_data)):
    print(tensor_data[i].shape)
    predict(tensor_data[i])



















#4319
#nagesh
    