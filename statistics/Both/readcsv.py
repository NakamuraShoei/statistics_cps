import numpy as np

def getRow(file, flag, type=None):
    csv = open(file, 'r')
    labels = toList(csv.readline())
    row = labels.index(flag)

    output = []
    while True:
        line = csv.readline()
        if (line == ''):
            break

        line_list = toList(line)
        output = output + [line_list[row]]
    csv.close()

    output = np.array(output)
    if (type is None):
        return output
    else:
        return output.astype(type)



def toList(line):
    output = line.strip('\n')
    output = output.split(',')

    return output


