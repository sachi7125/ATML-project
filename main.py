from simulator import MoMTSimSimulator
sim = MoMTSimSimulator(n_clients=300, n_steps=720, fraud_rate=0.10, seed=1000)
df  = sim.run()



