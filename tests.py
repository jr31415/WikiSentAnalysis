import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics import F1Score
import numpy as np
import time
import spacy
import pickle
import re
import glob
import json
from pathlib import Path
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()
"""
The following is copy pasted from main.ipynb
"""
class BiRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers = 2, num_outputs= 3):
        #Initalize the parameters of the model
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_outputs = num_outputs
        self.bidirectional = True
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, bidirectional = True, dropout=0.3)
        self.fc1 = nn.Linear(hidden_size * 2, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc_out = nn.Linear(64, num_outputs)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, padded_sequences, lengths):
        """Forward pass for the BiRNN -- Takes padded_sequences and lenghts
        and outputs the model output
        """
        packed = pack_padded_sequence(padded_sequences, lengths, batch_first=True) #Pack the inputted sequences
        output, hidden = self.rnn(packed) #Running the RNN
        output, dummy = pad_packed_sequence(output, batch_first=True)
        final_output = output[torch.arange(output.size(0)), lengths - 1]

        out = self.relu(self.fc1(final_output)) #Running the FC model on the output from the BiRNN
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.dropout(out)
        return self.fc_out(out)
        
#model = BiRNN(input_size=300, hidden_size=48, num_layers=2, num_outputs=3)

def collate_fn(batch):
    samples, labels = zip(*batch) #Get samples and labels from the batch
    lengths = torch.tensor([len(sample) for sample in samples]) #Get lengths
    samples_padded = pad_sequence(samples, batch_first=True) #Pad the senquences
    lengths, perm_ids = lengths.sort(descending=True) #Sort the lenghts by size and provide the indicies
    samples_padded = samples_padded[perm_ids] #Sort the samples by length
    labels = torch.tensor(labels)[perm_ids] #Sort the labels by length
    return samples_padded, lengths, labels

def train(model, dataloader, epochs, samples):
    loss_func = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    for epoch in range(epochs):
        overallloss = 0 
        for sampleid, (padded_batch, lengths, labels) in enumerate(dataloader):
            if sampleid == 0 and epoch == 0:
                timea = time.time()
            optimizer.zero_grad()
            model_output = model(padded_batch, lengths)
            loss = loss_func(model_output, labels)
            overallloss += loss.item() * labels.size(0)
            loss.backward()
            optimizer.step()
            if sampleid == 10 and epoch == 0:
                overalltime = time.time() - timea
                print(format(f"ETA: {(overalltime * (len(dataloader)/10)) * epochs} seconds"))
        if epoch % 5 == 0:
            print(format(f"Epoch {epoch}: Loss = {overallloss/samples}"))

    return model


nlp = spacy.load("en_core_web_lg")
with open("models/twittermodel144epochs.model", 'rb') as infile:
    model = pickle.load(infile)

def samplestring_to_num(sampleoutput):
    """Takes a list (sample, output) where sample is "Positive", "Negative", "Neutral",
    or "Irrelevant", and returns the same list, but the aforementioned terms are
    replaced with 0, 1, 2, or None
    """
    match sampleoutput[0]:
        case "Positive":
            return [0, sampleoutput[1]]
        case "Negative":
            return [1, sampleoutput[1]]
        case "Neutral":
            return [2, sampleoutput[1]]
        case "Irrelevant":
            return None

def format_data(input_data):
    """Takes unformated data from training/validation, and formats it into a list

    Input: input_data -- a string, represeting one line from twitter_training/validation
    """
    row = next(csv.reader([input_data]))[2:]
    if len(row) != 2:
        return None
    return samplestring_to_num(row)
    
def create_data(data_csv, max_samples=None):
    """Create data formatted for training and validation
    
    Inputs:
    data_csv -- a string, directory of a csv of training/validation data
    max_samples -- int, how many samples to include, default is all (useful for debugging)
    
    Output: (samples, outputs) samples -- a list of vectorized data, outputs -- the model output given
    the vectorized data
    """
    with open(data_csv, 'r') as infile:
        training = infile.read().split("\n")[:max_samples]
        formatted = [format_data(data) for data in training]
        formatted = [line for line in formatted if line is not None]
        (outputs, samples) = ([], [])
        for data in formatted:
            if data == None:
                continue
            tokens = [token.vector for token in nlp(data[1].lower()) if not token.is_space]
            if len(tokens) == 0:
                continue    
            outputs.append(data[0])
            samples.append(tokens)

    return (samples, outputs)



def create_model(training_data, output_location, input_size = 300, hidden_size = 64, num_layers = 2, num_outputs = 3,\
                 epochs = 96, batch_size = 32, preexisting_model = None, max_samples = None):
    """Creates a model and saves it to a file

    Inputs:
    training_data -- a string, directory of a csv of training data
    output_location -- a string, directory of where model is saved
    max_samples -- int, how many samples to include, default is all (useful for debugging)
    """
    if training_data.split(".")[-1] not in ["csv", "csv/"]:
        raise TypeError("training_data should be a csv file.")
   
    (samples, outputs) = create_data(training_data, max_samples)

    tensor_samples = [torch.tensor(sample, dtype=torch.float32) for sample in samples]
    dataset = list(zip(tensor_samples, outputs))
    dataloader = DataLoader(dataset, batch_size, shuffle=True, collate_fn=collate_fn)
    
    sampleslen = len(samples)
    if preexisting_model == None:
        model = BiRNN(input_size, hidden_size, num_layers, num_outputs)
    else:
        with open(preexisting_model, 'rb') as infile:
            model = pickle.load(infile)
    
    model = train(model, dataloader, epochs, sampleslen)
    
    print(format(f"Writing to {output_location}..."))
    with open(output_location, 'wb') as outfile:
        pickle.dump(model, outfile)
    print("Model created successfully!")

def _cleanup_section(text):
    """Takes an unformatted section of text,
    and cleans it up, removing any bracketed numbers
    and newlines
    """
    chars = "/()\"'$*"
    text = re.sub(r"\[(.*?)\]", "", text)
    for char in chars:
        text = text.replace(char, "")
    text = text.replace("\n", " ")
    text = text.strip()
    return text

def _get_sections(text):
    """Takes in a specially formatted txt file
    containing a wikipedia article, and returns
    the text from each section
    """
    sections = dict()
   
    sections_list = text.split("_____")

    topics = [section.split("\n")[0] for section in sections_list if section.split() != ""]

    for topic_id, topic in enumerate(topics):
        sections[topic] = sections_list[topic_id][len(topic):]
    
    if "External links" in sections.keys():
        del sections["External links"]
    
    return sections

"""
End of main.ipynb code
"""

def validate_model(model, validation_samples):
    """Model validation -- takes a model and validations samples as
    an input with an optional parameter being max_samples which is used
    to evaluate with a certain amount of samples from validation_samples,
    and outputs (model accuracy, f1 score)
    """
    model.eval()
    with torch.no_grad():
        f1_metric = F1Score(task="multiclass", average="macro", num_classes=3)
        predictions = []
        true = []
        
        loss = nn.CrossEntropyLoss()
        overallloss = 0
        acc = 0
        (samples, outputs) = zip(*(([token.vector for token in nlp(x.split(":", 1)[1].lower()) if not token.is_space], {0: 1, 1: 2, 2: 0}[int(x.split(":", 1)[0])]) for x in validation_samples.split("\n") if x.strip()))
        
        for (sample, output) in zip(samples, outputs):
            out = torch.tensor(sample, dtype=torch.float32).unsqueeze(0)
            modeloutput = model(out, torch.tensor([out.size(1)]))
            pred = torch.argmax(modeloutput, dim=1).item()
        
            predictions.append(pred)
            true.append(output)
            
            if pred == output:
                acc += 1
                
        
        f1 = f1_metric(torch.tensor(predictions), torch.tensor(true)).item()
        return (acc/len(samples), f1)

preds = Path("valid.txt").read_text()

def test_vader():
    text = [line[2:] for line in preds.split("\n") if line.strip()]
    outs = [line[0] for line in preds.split("\n") if line.strip()]

    errors = []
    for t, o in zip(text, outs):
        if not t.strip():
            continue
        score = 2 if analyzer.polarity_scores(t)["compound"] >= 0.05 else 0 if analyzer.polarity_scores(t)["compound"] <= -0.05 else 1
        errors.append(int(o) == score)

    return 1 - sum(errors) / len(errors)



def ci():
    def pool(*articles):
        sentences = {}
        for article in articles:
            text = Path(article).read_text()
            sections = _get_sections(text)
            for section in sections.items():
                if not section[0] in sentences.keys():
                    sentences[section[0]] = set()
                sentences[section[0]].update([sample.strip() for sample in _cleanup_section(section[1]).split(".") if sample.replace(" ", "") != ""])

        for s in sentences.items():
            sentences[s[0]] = sorted(list(s[1]))
        
        return sentences

    _CI = 95
    _BOOTSTRAPS = 10000
    # Ranges are in the format article: [((starta, stopa), (startb, stopb)), ((startaa, stopaa), (startab, stopab))]},
    # where starta and stopa are a window lasting a month right before the event, startb and stopb are a window of a month a month after the event
    _RANGES = {"apple": [(
                    (
                        "wikipedia articles/apple/Apple_2024 08 07 07:16.txt", 
                        "wikipedia articles/apple/Apple_2024 09 07 19:48.txt"), 
                    (
                        "wikipedia articles/apple/Apple_2024 10 08 15:25.txt",
                        "wikipedia articles/apple/Apple_2024 11 08 16:30.txt"
                    ))], 
               "charli xcx": [(
                   (
                       "wikipedia articles/charli xcx/Charli XCX_2024 05 06 12:50.txt",
                       "wikipedia articles/charli xcx/Charli XCX_2024 06 06 15:41.txt"),
                   (
                       "wikipedia articles/charli xcx/Charli XCX_2024 07 06 14:50.txt",
                       "wikipedia articles/charli xcx/Charli XCX_2024 08 06 15:18.txt" 
                   ))], 
               "dave grohl": [(
                   (
                       "wikipedia articles/dave grohl/Dave Grohl_2024 08 04 03:02.txt",
                       "wikipedia articles/dave grohl/Dave Grohl_2024 09 04 01:52.txt"), 
                    (
                        "wikipedia articles/dave grohl/Dave Grohl_2024 10 04 06:29.txt",
                        "wikipedia articles/dave grohl/Dave Grohl_2024 11 04 10:18.txt"
                    ))], 
               "russia": [(
                   (
                       "wikipedia articles/russia/Russia_2022 01 22 00:57.txt",
                       "wikipedia articles/russia/Russia_2022 02 21 11:36.txt"), 
                   (
                       "wikipedia articles/russia/Russia_2022 03 22 11:19.txt",
                       "wikipedia articles/russia/Russia_2022 04 22 23:30.txt"
                   ))], 
               "ukraine": [(
                   (
                       "wikipedia articles/ukraine/Ukraine_2022 01 19 11:39.txt",
                       "wikipedia articles/ukraine/Ukraine_2022 02 20 21:54.txt"),
                   (
                       "wikipedia articles/ukraine/Ukraine_2022 03 23 01:02.txt",
                       "wikipedia articles/ukraine/Ukraine_2022 04 24 06:21.txt"
                   ))], 
               "zionism": [(
                   (
                       "wikipedia articles/zionism/Zionism_2023 08 26 12:16.txt",
                       "wikipedia articles/zionism/Zionism_2023 09 26 03:14.txt"),
                   (
                       "wikipedia articles/zionism/Zionism_2023 11 11 18:06.txt",
                       "wikipedia articles/zionism/Zionism_2023 12 11 20:30.txt")),
                   ((
                      "wikipedia articles/zionism/Zionism_2024 08 14 01:22.txt",
                      "wikipedia articles/zionism/Zionism_2024 09 14 12:17.txt"
                   ),
                   (
                      "wikipedia articles/zionism/Zionism_2024 10 17 07:30.txt",
                      "wikipedia articles/zionism/Zionism_2024 11 17 23:58.txt" 
                   ))]}


    #TODO: finish this
print(f"Model: {validate_model(model, preds)}")
print(f"Vader: {test_vader()}")
print(f"CI: {ci()}")