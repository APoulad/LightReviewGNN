import torch as t
import torch.nn.functional as F
import Utils.TimeLogger as logger
from Utils.TimeLogger import log
from Params import args
from Model import LightGCN
from DataHandler import DataHandler
import numpy as np
import pickle
from Utils.Utils import *
import os
import pruning_gcn

device = t.device("cuda" if t.cuda.is_available() else "cpu")

class Coach:
	def __init__(self, handler):
		self.handler = handler

		print('USER', args.user, 'ITEM', args.item)
		print('NUM OF INTERACTIONS', self.handler.trnLoader.dataset.__len__())
		self.metrics = dict()
		mets = ['Loss', 'preLoss', 'Recall', 'NDCG', 'Hit']
		for met in mets:
			self.metrics['Train' + met] = list()
			self.metrics['Test' + met] = list()

	def makePrint(self, name, ep, reses, save):
		ret = 'Epoch %d/%d, %s: ' % (ep, args.epoch_tea, name)
		for metric in reses:
			val = reses[metric]
			ret += '%s = %.4f, ' % (metric, val)
			tem = name + metric
			if save and tem in self.metrics:
				self.metrics[tem].append(val)
		ret = ret[:-2] + '  '
		return ret

	def run(self):
		best_acc = {'Recall': 0.,  'NDCG': 0., 'Hit': 0.}
		self.prepareModel()
		log('Model Prepared')
		if args.load_model_tea != None:
			self.loadModel()
			stloc = len(self.metrics['TrainLoss']) * args.tstEpoch - (args.tstEpoch - 1)
		else:
			stloc = 0
			log('Model Initialized')
		for ep in range(stloc, args.epoch_tea):
			tstFlag = (ep % args.tstEpoch == 0)
			reses = self.trainEpoch()
			log(self.makePrint('Train', ep, reses, tstFlag))
			if tstFlag:
				reses = self.testEpoch()
				if reses['Recall'] >= best_acc['Recall']:
					best_acc['Recall'] = reses['Recall']
					best_acc['NDCG'] = reses['NDCG']
					best_acc['Hit'] = reses['Hit']
					self.saveHistory()

				log(self.makePrint('Test', ep, reses, tstFlag))
				#self.saveHistory()
			print("#################best for now###########################")
			print(best_acc)
			print()
		reses = self.testEpoch()
		log(self.makePrint('Test', args.epoch_tea, reses, True))
		#self.saveHistory()
		return best_acc

	def prepareModel(self):
		self.model = LightGCN(self.handler.review_graph).to(device)
		self.opt = t.optim.Adam(self.model.parameters(), lr=args.lr, weight_decay=0)
	
	def trainEpoch(self):
		trnLoader = self.handler.trnLoader
		trnLoader.dataset.negSampling()
		epLoss, epPreLoss = 0, 0
		steps = max(1, len(trnLoader))
		for i, tem in enumerate(trnLoader):
			ancs, poss, negs = tem
			ancs = ancs.long().to(device)
			poss = poss.long().to(device)
			negs = negs.long().to(device)

			uEmbeds, iEmbeds = self.model(self.handler.adj_tea)
			mainLoss = -F.logsigmoid(self.model.pairPredictwEmbeds(uEmbeds, iEmbeds, ancs, poss, negs)).mean()
			regLoss = calcRegLoss(model=self.model) * args.reg
			loss = mainLoss + regLoss

			if not t.isfinite(loss):
				log('Step %d/%d: non-finite loss skipped         ' % (i, steps), save=False, oneline=True)
				continue
			epLoss += loss.item()
			epPreLoss += mainLoss.item()
			regLoss = regLoss.item()
			self.opt.zero_grad()
			loss.backward()
			if args.grad_clip and args.grad_clip > 0:
				t.nn.utils.clip_grad_norm_(self.model.parameters(), args.grad_clip)
			self.opt.step()
			log('Step %d/%d: loss = %.3f, regLoss = %.3f         ' % (i, steps, loss, regLoss), save=False, oneline=True)
		ret = dict()
		ret['Loss'] = epLoss / steps
		ret['preLoss'] = epPreLoss / steps
		return ret

	def testEpoch(self):
		t.cuda.empty_cache()
		tstLoader = self.handler.tstLoader
		epRecall, epNdcg, epHit = [0] * 3
		i = 0
		num = tstLoader.dataset.__len__()
		steps = num // args.tstBat
		with t.no_grad():
			for usr, trnMask in tstLoader:
				i += 1
				usr = usr.long().to(device)
				trnMask = trnMask.to(device)

				allPreds = self.model.testPred(usr, trnMask, self.handler.adj_tea)
				_, topLocs = t.topk(allPreds, args.topk)
				recall, ndcg, hit = self.calcRes(topLocs.cpu().numpy(), self.handler.tstLoader.dataset.tstLocs, usr)
				epRecall += recall
				epNdcg += ndcg
				epHit += hit
				log('Steps %d/%d: recall = %.2f, ndcg = %.2f, hit = %.2f          ' % (i, steps, recall, ndcg, hit), save=False, oneline=True)
		ret = dict()
		ret['Recall'] = epRecall / num
		ret['NDCG'] = epNdcg / num
		ret['Hit'] = epHit / num
		return ret

	def calcRes(self, topLocs, tstLocs, batIds):
		assert topLocs.shape[0] == len(batIds)
		allRecall = allNdcg = allHit = 0
		for i in range(len(batIds)):
			temTopLocs = list(topLocs[i])
			temTstLocs = tstLocs[batIds[i]]
			tstNum = len(temTstLocs)
			maxDcg = np.sum([np.reciprocal(np.log2(loc + 2)) for loc in range(min(tstNum, args.topk))])
			recall = dcg = 0
			for val in temTstLocs:
				if val in temTopLocs:
					recall += 1
					dcg += np.reciprocal(np.log2(temTopLocs.index(val) + 2))
			recall = recall / tstNum
			ndcg = dcg / maxDcg
			allRecall += recall
			allNdcg += ndcg
			allHit += 1 if dcg > 0 else 0
		return allRecall, allNdcg, allHit

	def saveHistory(self):
		if args.epoch_tea == 0:
			return
		os.makedirs(os.path.dirname(args.his_save_path) or ".", exist_ok=True)
		os.makedirs(os.path.dirname(args.model_save_path) or ".", exist_ok=True)
		with open( args.his_save_path + '.his', 'wb') as fs:
			pickle.dump(self.metrics, fs)

		content = {
			'model': self.model,
		}
		t.save(content,  args.model_save_path + '.mod')
		log('Model Saved: %s' % args.model_save_path)

	def loadModel(self):
		ckp = t.load( args.load_model_tea + '.mod')
		self.model = ckp['model']
		self.opt = t.optim.Adam(self.model.parameters(), lr=args.lr, weight_decay=0)

		with open(args.load_his_tea + '.his', 'rb') as fs:
			self.metrics = pickle.load(fs)
		log('Model Loaded')	

if __name__ == '__main__':
	os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
	logger.saveDefault = True
	pruning_gcn.print_args(args)
	log('Start')
	handler = DataHandler()
	handler.LoadData()
	log('Load Data')

	coach = Coach(handler)
	best_acc = coach.run()
	print("#########################Final Best Acc###########################")
	print(best_acc)
