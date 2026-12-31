%load_ext autoreload
%autoreload 2

import sys, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import corner
import pickle
import json

from astropy.io import fits
from astropy.wcs import WCS
import astropy.units as u

sys.path.append('/Users/mnmartinez/Desktop/lensed_qso/fitting_spec/lensqso-specfit')
plt.rc("font", family='serif')
plt.rc("text", usetex=True)
from spectrum_model import QuasarSpectrum
from multi_spectrum import MultiSpectrum, ParamHandler
from multi_spec_fitter import Optimizer, PSO, MCMCSampler, FittingSequence


params = json.load(open(sys.argv[1]))

F = fits.open(params['data']['ref_fits'])
wcs = WCS(F[0].header)

lam_unshift = wcs.array_index_to_world(0,0,np.arange(F[0].header['NAXIS1']))[0].to(u.angstrom).value
lam = lam_unshift/(params['metadata']['redshift']+1)
lam_limits = params['data']['lambda_limits']
lam = lam[lam_limits[0]:lam_limits[1]]

data = pickle.load(open(params['data']['fluxes_file'], 'rb'))
err = pickle.load(open(params['data']['sigs_file'], 'rb'))
kwargs_data = {}


for i in params['data']['components']:
    flux = data[params['data']['comp_structure'][i]][params['data']['comp_indices'][i]][lam_limits[0]:lam_limits[1]]
    f_err = err[params['data']['comp_structure'][i]][params['data']['comp_indices'][i]][lam_limits[0]:lam_limits[1]]
    kwargs_data[i] = np.array([lam, flux, f_err])


mask = params['data']['mask_indices']
mask_dict = {}
for i in params['data']['components']:
    m = np.ones_like(lam)
    for j in mask[i]:
        m[j - lam_limits[0]] = 0
    mask_dict[i] = m

kwargs_likelihood = {'mask_dict':mask_dict,
                     'tol_positive': -5e-2}


fitting_seq = pickle.load(open('../fitting_spec/1422/mcmc_chain.pickle', 'rb'))
chain_seq = fitting_seq.chain



qso_spec = fitting_seq.multi_spec

mcmc_sampler = MCMCSampler(qso_spec, kwargs_likelihood=kwargs_likelihood)
mcmc_sampler.samples_mcmc = chain_seq[0][3][chain_seq[0][4]>-1*np.inf]
#mcmc_sampler.samples_mcmc = okchain


# calculate statistics stuff
spec = qso_spec.simulateSpectra(fitting_seq.chain[0][2], print_res_stats=False, plot=False, mask_dict = mask_dict)
n = 0
for i in spec.keys():
    if i in mask_dict.keys():
        n += spec[i][mask_dict[i] == 1].size
    else:
        mask_dict[i] = np.ones_like(spec[i])
        n += spec[i].size
k = qso_spec.param_handler.nb_free_params
logL = (chain_seq[0][1]) #likelihood

aic = 2*k - 2*logL
bic = k*np.log(n) - 2*logL

s2 = []
model = []
data = []
for i in kwargs_data.keys():
    s2.append(kwargs_data[i][2][mask_dict[i] == 1]**2)
    data.append(kwargs_data[i][1][mask_dict[i] == 1])
    model.append(spec[i][mask_dict[i] == 1])
s2 = np.concatenate(s2)
model = np.concatenate(model)
data = np.concatenate(data)

chi2 = np.sum(s2 ** -1 * (data - model) **2)
red_chi2 = chi2/(n-k)

print('LogL',logL,"AIC",aic,"BIC",bic,"chi^2",chi2,"chi^2_v",red_chi2)

#corner.corner(chain_seq[0][3], labels = mcmc_sampler.multi_spec.param_handler.free_nonlinear_param_list)
#plt.savefig('big_corner.png')
kwargs_values_best = fitting_seq.get_kwargs_values_best(plot=False)
frdict = qso_spec.get_flux_ratios_of_feature(kwargs_values_best,
                                             'OIII_narrow_doublet')


ratios = ['OIII_narrow_doublet','continuum','Hbeta_broad','Hbeta_narrow',['Hbeta_broad','Hbeta_narrow']]

narrow_doublet_fluxratios_post, fr_names = mcmc_sampler.flux_ratio_posterior(ratios,
                                                    ref_image='C', n_samples=20000, n_burn_add=7000)


