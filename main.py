import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import math
import tqdm


class My_dataset(Dataset):
    def __init__(self, dos, energy, meta):
        super().__init__()
        self.dos = dos
        self.energy = energy
        self.meta = meta
    def __getitem__(self, index):
        return self.dos[:,index], self.energy[index], self.meta[index]
    def __len__(self):
        return len(self.energy)

class my_selfattention1(nn.Module):
    def __init__(self, embed_dim=200, num_heads=4):
        super(my_selfattention1, self).__init__()
        self.pre_linear = nn.Linear(embed_dim, embed_dim*3,bias=False)
        self.post_linear = nn.Linear(embed_dim, embed_dim,bias=False)
        self.relu = nn.PReLU()
        self.num_head = num_heads
        self.softmax = nn.Softmax(dim=-1)
        self.mask = (torch.zeros(208,208)).cuda()
        self.mask[  0:2  ,  0:2  ] = -10000
        self.mask[  2:8  ,  2:8  ] = -10000
        self.mask[  8:18 ,  8:18 ] = -10000
        self.mask[ 18:32 , 18:32 ] = -10000
        self.mask[ 32:34 , 32:34 ] = -10000
        self.mask[ 34:40 , 34:40 ] = -10000
        self.mask[ 40:50 , 40:50 ] = -10000
        self.mask[ 50:64 , 50:64 ] = -10000
        self.mask[ 64:66 , 64:66 ] = -10000
        self.mask[ 66:72 , 66:72 ] = -10000
        self.mask[ 72:82 , 72:82 ] = -10000
        self.mask[ 82:96 , 82:96 ] = -10000
        self.mask[ 96:98 , 96:98 ] = -10000
        self.mask[ 98:104, 98:104] = -10000
        self.mask[104:106,104:106] = -10000
        self.mask[106:112,106:112] = -10000
        self.mask[112:122,112:122] = -10000
        self.mask[122:136,122:136] = -10000
        self.mask[136:138,136:138] = -10000
        self.mask[138:144,138:144] = -10000
        self.mask[144:154,144:154] = -10000
        self.mask[154:168,154:168] = -10000
        self.mask[168:170,168:170] = -10000
        self.mask[170:176,170:176] = -10000
        self.mask[176:186,176:186] = -10000
        self.mask[186:200,186:200] = -10000
        self.mask[200:202,200:202] = -10000
        self.mask[202:208,202:208] = -10000
        self.mask[  0:104,104:208] = -10000
        self.mask[104:208,  0:104] = -10000
    def forward(self, ipt):
        #print(ipt.shape)
        len_seq, batch_size, emb_dim = ipt.shape
        q, k, v = self.relu(self.pre_linear(ipt)).chunk(3, dim=-1)
        q = q.contiguous().view(len_seq, batch_size * self.num_head, emb_dim//self.num_head).transpose(0, 1)
        k = k.contiguous().view(len_seq, batch_size * self.num_head, emb_dim//self.num_head).transpose(0, 1)
        v = v.contiguous().view(len_seq, batch_size * self.num_head, emb_dim//self.num_head).transpose(0, 1)
        attn_weights = torch.bmm(q, k.transpose(1,2))+torch.bmm(k,q.transpose(1,2))
        tem_mask=torch.zeros_like(attn_weights)
        tem_mask[attn_weights==0]=-10000
        attn_weights = (attn_weights+self.mask+tem_mask) * ((emb_dim) ** -0.5)
        #attn_softmax_weights = attn_weights/(attn_weights.max(1,True)[0].max(2,True)[0]+1e-7)
        attn_softmax_weights = self.softmax(attn_weights.view(batch_size*self.num_head, len_seq*len_seq)).view(batch_size*self.num_head, len_seq, len_seq)
        attn_output = torch.bmm(attn_softmax_weights, v)
        attn_output = attn_output.transpose(0, 1).contiguous().view(len_seq, batch_size, emb_dim)
        attn_output = self.post_linear(attn_output)
        attn_softmax_weights = attn_softmax_weights.view(batch_size, self.num_head, len_seq, len_seq)
        attn_softmax_weights = attn_softmax_weights.mean(dim=1)
        attn_weights = attn_weights.view(batch_size, self.num_head, len_seq, len_seq)
        attn_weights = attn_weights.mean(dim=1)
        return attn_output, attn_softmax_weights, attn_weights

class energytrans1(nn.Module):
    def __init__(self, dim=200, l1=500,l2=500):
        super(energytrans1, self).__init__()
        self.PreLinear = nn.Linear(in_features=500,out_features=dim,bias=False)
        self.Self_Attn1 = my_selfattention1(embed_dim = dim, num_heads = 4)
        self.DP = nn.Dropout(p = 0.2)
        self.FN = nn.Flatten()
        self.LNx1 = nn.Linear(dim*208, l1,bias=False)
        self.LNx2 = nn.Linear(l1, l2,bias=False)
        self.LNx3 = nn.Linear(l2, l1,bias=False)
        self.LNx4 = nn.Linear(l1, 1,bias=False)
        self.relu = nn.ReLU()
    def forward(self, x):
        y0 = self.PreLinear(x.permute(1,0,2))
        #y0 = x.permute(1,0,2)
        y, _,  _ = self.Self_Attn1(y0)
        y = y + y0
        y = y.permute(1,0,2)
        y = self.FN(y)
        y = self.DP(y)
        y = self.LNx1(y)
        y1 = self.relu(y)
        y = self.LNx2(y1)
        y = self.relu(y)
        y = self.LNx3(y)
        y = self.relu(y)
        y = y + y1
        y = self.LNx4(y)
        y = self.relu(y)
        return y.sum(-1)

class my_selfattention2(nn.Module):
    def __init__(self, embed_dim=200, num_heads=4):
        super(my_selfattention2, self).__init__()
        self.pre_linear = nn.Linear(embed_dim, embed_dim*3,bias=False)
        self.post_linear = nn.Linear(embed_dim, embed_dim,bias=False)
        self.relu = nn.PReLU()
        self.num_head = num_heads
        self.softmax = nn.Softmax(dim=-1)
        self.mask = (torch.zeros(208,208)).cuda()
        self.mask[  0:2  ,104:106] = -10000
        self.mask[  2:8  ,106:112] = -10000
        self.mask[  8:18 ,112:122] = -10000
        self.mask[ 18:32 ,122:136] = -10000
        self.mask[ 32:34 ,136:138] = -10000
        self.mask[ 34:40 ,138:144] = -10000
        self.mask[ 40:50 ,144:154] = -10000
        self.mask[ 50:64 ,154:168] = -10000
        self.mask[ 64:66 ,168:170] = -10000
        self.mask[ 66:72 ,170:176] = -10000
        self.mask[ 72:82 ,176:186] = -10000
        self.mask[ 82:96 ,186:200] = -10000
        self.mask[ 96:98 ,200:202] = -10000
        self.mask[ 98:104,200:208] = -10000
        self.mask[104:106,  0:2  ] = -10000
        self.mask[106:112,  2:8  ] = -10000
        self.mask[112:122,  8:18 ] = -10000
        self.mask[122:136, 18:32 ] = -10000
        self.mask[136:138, 32:34 ] = -10000
        self.mask[138:144, 34:40 ] = -10000
        self.mask[144:154, 40:50 ] = -10000
        self.mask[154:168, 50:64 ] = -10000
        self.mask[168:170, 64:66 ] = -10000
        self.mask[170:176, 66:72 ] = -10000
        self.mask[176:186, 72:82 ] = -10000
        self.mask[186:200, 82:96 ] = -10000
        self.mask[200:202, 96:98 ] = -10000
        self.mask[202:208, 98:104] = -10000
        self.mask[104:106,104:106] = -10000
        self.mask[106:112,106:112] = -10000
        self.mask[112:122,112:122] = -10000
        self.mask[122:136,122:136] = -10000
        self.mask[136:138,136:138] = -10000
        self.mask[138:144,138:144] = -10000
        self.mask[144:154,144:154] = -10000
        self.mask[154:168,154:168] = -10000
        self.mask[168:170,168:170] = -10000
        self.mask[170:176,170:176] = -10000
        self.mask[176:186,176:186] = -10000
        self.mask[186:200,186:200] = -10000
        self.mask[200:202,200:202] = -10000
        self.mask[202:208,202:208] = -10000
        self.mask[  0:104,  0:104] = -10000
        #self.mask[104:208,104:208] = -10000
    def forward(self, ipt):
        #print(ipt.shape)
        len_seq, batch_size, emb_dim = ipt.shape
        q, k, v = self.relu(self.pre_linear(ipt)).chunk(3, dim=-1)
        q = q.contiguous().view(len_seq, batch_size * self.num_head, emb_dim//self.num_head).transpose(0, 1)
        k = k.contiguous().view(len_seq, batch_size * self.num_head, emb_dim//self.num_head).transpose(0, 1)
        v = v.contiguous().view(len_seq, batch_size * self.num_head, emb_dim//self.num_head).transpose(0, 1)
        attn_weights = torch.bmm(q, k.transpose(1,2))+torch.bmm(k,q.transpose(1,2))
        tem_mask=torch.zeros_like(attn_weights)
        tem_mask[attn_weights==0]=-10000
        attn_weights = (attn_weights+self.mask+tem_mask) * ((emb_dim) ** -0.5)
        #attn_softmax_weights = attn_weights/(attn_weights.max(1,True)[0].max(2,True)[0]+1e-7)
        attn_softmax_weights = self.softmax(attn_weights.view(batch_size*self.num_head, len_seq*len_seq)).view(batch_size*self.num_head, len_seq, len_seq)
        attn_output = torch.bmm(attn_softmax_weights, v)
        attn_output = attn_output.transpose(0, 1).contiguous().view(len_seq, batch_size, emb_dim)
        attn_output = self.post_linear(attn_output)
        attn_softmax_weights = attn_softmax_weights.view(batch_size, self.num_head, len_seq, len_seq)
        attn_softmax_weights = attn_softmax_weights.mean(dim=1)
        attn_weights = attn_weights.view(batch_size, self.num_head, len_seq, len_seq)
        attn_weights = attn_weights.mean(dim=1)
        return attn_output, attn_softmax_weights, attn_weights

class energytrans2(nn.Module):
    def __init__(self, dim=200, l1=500,l2=500):
        super(energytrans2, self).__init__()
        self.PreLinear = nn.Linear(in_features=500,out_features=dim,bias=False)
        self.Self_Attn1 = my_selfattention2(embed_dim = dim, num_heads = 4)
        self.DP = nn.Dropout(p = 0.2)
        self.FN = nn.Flatten()
        self.LNx1 = nn.Linear(dim*208, l1,bias=False)
        self.LNx2 = nn.Linear(l1, l2,bias=False)
        self.LNx3 = nn.Linear(l2, l1,bias=False)
        self.LNx4 = nn.Linear(l1, 1,bias=False)
        self.relu = nn.ReLU()
    def forward(self, x):
        y0 = self.PreLinear(x.permute(1,0,2))
        #y0 = x.permute(1,0,2)
        y, _,  _ = self.Self_Attn1(y0)
        y = y + y0
        y = y.permute(1,0,2)
        y = self.FN(y)
        y = self.DP(y)
        y = self.LNx1(y)
        y1 = self.relu(y)
        y = self.LNx2(y1)
        y = self.relu(y)
        y = self.LNx3(y)
        y = self.relu(y)
        y = y + y1
        y = self.LNx4(y)
        y = -self.relu(y)
        return y.sum(-1)
    
class energytrans(nn.Module):
    def __init__(self, dim=200, l1=500,l2=500):
        super(energytrans, self).__init__()
        self.trans1 = energytrans1(dim, l1, l2)
        self.trans2 = energytrans2(dim, l1, l2)
    def forward(self, x):
        return self.trans1(x) + self.trans2(x)

def get_k_fold_data(k, i, X, y, idx):
    assert k > 1
    fold_size = X.shape[1] // k
    X_train, y_train, m_train = None, None, None
    for j in range(k):
        iidx = slice(j * fold_size, (j + 1) * fold_size)
        X_part, y_part = X[:, idx[iidx], :], y[idx[iidx]]
        if j == i:
            X_valid, y_valid = X_part, y_part
        elif X_train is None:
            X_train, y_train = X_part, y_part
        else:
            X_train = torch.cat((X_train, X_part), dim=1)
            y_train = torch.cat((y_train, y_part), dim=0)
    return X_train, y_train, X_valid, y_valid

err = np.zeros((4,5,400))
model = [energytrans().cuda() for _ in range(5)]

source = torch.load('source.pth')
target = torch.load('target.pth')
numtarget = len(target)
idx = np.arange(numtarget)
np.random.shuffle(idx)

for k in range(5):
    train_dos, train_energy, test_dos, test_energy = get_k_fold_data(5, k, source.type(torch.float32), target.type(torch.float32), idx)
    train_dataset = My_dataset(train_dos.cuda(), train_energy.cuda(),torch.zeros_like(train_energy).cuda())
    train_loader = DataLoader(train_dataset, batch_size=200, shuffle=True)
    test_dataset = My_dataset(test_dos.cuda(), test_energy.cuda(),torch.zeros_like(test_energy).cuda())
    test_loader = DataLoader(test_dataset, batch_size=800, shuffle=False)
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=0.0002)
    def lambda0(epoch):
        if epoch<50:
            return (epoch/50)*2.5
        else:
            return (math.cos(((epoch-100)%200)/200*2*math.pi)+1.5)*math.exp(-(epoch)/500)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda0)
    Loss = nn.SmoothL1Loss()
    with tqdm.tqdm(range(400)) as t:
        for epoch in t:
            for _, (dos, energy_label,_) in enumerate(train_loader):
                energy_pred = model(dos.type(torch.float32))
                loss = Loss(energy_pred, energy_label)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            scheduler.step()
            with torch.no_grad():
                tempredict, temtarget = None, None
                for _, (dos, energy_label,_) in enumerate(train_loader):
                    energy_pred = model(dos.type(torch.float32)).detach()
                    if tempredict == None:
                        tempredict = energy_pred
                        temtarget = energy_label
                    else:
                        tempredict = torch.cat((tempredict, energy_pred.detach()))
                        temtarget = torch.cat((temtarget, energy_label.detach()))
                trainMAE=((tempredict-temtarget.cuda())).detach().abs().mean().item()
                trainMAPE=((tempredict-temtarget.cuda())/temtarget.cuda()).detach().abs().mean().item()*100
                tempredict = None
                for _, (dos, energy_label,_) in enumerate(test_loader):
                    energy_pred = model(dos.type(torch.float32)).detach()
                    if tempredict == None:
                        tempredict = energy_pred
                    else:
                        tempredict = torch.cat((tempredict, energy_pred.detach()))
                testMAE=((tempredict-test_energy.cuda())).detach().abs().mean().item()
                testMAPE=((tempredict-test_energy.cuda())/test_energy.cuda()).detach().abs().mean().item()*100
                t.set_postfix({'trainMAPE':'{:.3f}'.format(trainMAPE),
                               'trainMAE':'{:.3f}'.format(trainMAE),
                               'testMAPE':'{:.3f}'.format(testMAPE),
                               'testMAE':'{:.3f}'.format(testMAE)})
                err[0,k,int((epoch+1)/2)-1] = trainMAPE
                err[1,k,int((epoch+1)/2)-1] = trainMAE
                err[2,k,int((epoch+1)/2)-1] = testMAPE
                err[3,k,int((epoch+1)/2)-1] = testMAE
                if best>testMAE:
                    best=testMAE
                    torch.save(model,'model'+str(k)+'.pkl')
                    cnt=0
                else:
                    cnt+=1
                    if cnt>=50:
                        break
