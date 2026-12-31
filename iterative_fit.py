import sys, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import corner
import pickle
from scipy.signal import savgol_filter
from astropy.io import fits
from astropy.wcs import WCS
import astropy.units as u

sys.path.append('/Users/mnmartinez/Desktop/lensed_qso/lensqso-specfit')

from spectrum_model import QuasarSpectrum
from multi_spectrum import MultiSpectrum, ParamHandler
from multi_spec_fitter import Optimizer, PSO, MCMCSampler, FittingSequence

import json

params = json.load(open(sys.argv[1]))

kwargs_model_full = params['modelParams']['kwargs_model_full']
kwargs_model_fit_indices = params['modelParams']['kwargs_model_fit_indices']
kwargs_fixed_full = params['modelParams']['kwargs_fixed_full']
kwargs_fixed_fit_indices = params['modelParams']['kwargs_fixed_fit_indices']

n_fits = params['fittingParams']['n_iterations']

line = params['fittingParams']['FR_line']

def construct_kwargs(i, kwargs_model, kwargs_fixed, kwargs_model_fit_indices, kwargs_fixed_fit_indices):
    km = {}; kf = {}
    for comp in kwargs_model.keys():
        km[comp] = []
        if not isinstance(kwargs_model[comp], str):
            for ind, feature in enumerate(kwargs_model[comp]):
                if kwargs_model_fit_indices[comp][ind][i]:
                    km[comp].append(kwargs_model[comp][ind])
        else: #continuum
            km[comp] = None
            if kwargs_model_fit_indices[comp][i]:
                km[comp] = kwargs_model[comp]
    for comp in kwargs_fixed['fixed_params'].keys():
        kf[comp] = []
        if not isinstance(kwargs_fixed['fixed_params'][comp], str):
            for ind, feature in enumerate(kwargs_fixed['fixed_params'][comp]):
                if kwargs_fixed_fit_indices[comp][ind][i]:
                    kf[comp].append(kwargs_fixed['fixed_params'][comp][ind])
        else: #continuum? I dont think this actually works though
            if kwargs_fixed_fit_indices[comp][i]:
                kf[comp] = kwargs_fixed['fixed_params'][comp]
    kwargs_fixed_out = {'ref_image':kwargs_fixed['ref_image'], 'fixed_params':kf}
    return km, kwargs_fixed_out



F = fits.open(params['data']['ref_fits'])
wcs = WCS(F[0].header)

lam_unshift = wcs.array_index_to_world(0,0,np.arange(F[0].header['NAXIS1']))[0].to(u.angstrom).value
lam_full = lam_unshift/(params['metadata']['redshift']+1)
lam_limits = params['data']['lambda_limits']
lam = lam_full[lam_limits[0]:lam_limits[1]]

data = pickle.load(open(params['data']['fluxes_file'], 'rb'))
err = pickle.load(open(params['data']['sigs_file'], 'rb'))
kwargs_data = {}


for i in params['data']['components']:
    flux = data[params['data']['comp_structure'][i]][params['data']['comp_indices'][i]]
    f_err = err[params['data']['comp_structure'][i]][params['data']['comp_indices'][i]]
    
    if not params['errorEstParams']['override']:
        cl = params['errorEstParams']['smooth_limits'][0]
        ch = params['errorEstParams']['smooth_limits'][1]

        smoothed = savgol_filter(flux, window_length=params['errorEstParams']['window_size'],
                                    polyorder=params['errorEstParams']['order'])
        diff = flux[cl:ch] - smoothed[cl:ch]
        scaling = np.std(diff/f_err[cl:ch])
        print("Component "+i+" scaling: "+str(scaling))

        gs_kw = dict(width_ratios=[1], height_ratios=[3, 1])
        fig, ax = plt.subplot_mosaic([['top'],['bot']],gridspec_kw=gs_kw, figsize=(7, 3.5),layout="constrained")
        ax['top'].scatter((lam_full)[:-1], flux, s=1, label = 'spectrum')
        ax['top'].scatter((lam_full)[:-1], smoothed, s=1, label = 'filtered spectrum')
        ax['top'].axvspan((lam_full)[cl], (lam_full)[ch], color='0.5', alpha=0.1, label = 'continuum region')
        ax['top'].scatter([],[],color='0.5', s=1, label = 'normalized residuals')
        ax['bot'].plot((lam_full)[cl:ch], np.zeros(shape=ch-cl), '--', color='k', markersize=1)
        ax['bot'].scatter((lam_full)[cl:ch], diff/f_err[cl:ch], color='0.5', s=1)
        ax['top'].set_title('Image '+i)
        ax['top'].legend(fontsize='x-small', loc='upper left')
        plt.savefig('scaling_plot_'+i+'.png')
        if params['errorEstParams']['plot']:
            plt.show()
        plt.close('all')
        f_err *= scaling
    kwargs_data[i] = np.array([lam, flux[lam_limits[0]:lam_limits[1]], f_err[lam_limits[0]:lam_limits[1]]])

        


mask = params['data']['mask_indices']

mask_dict = {}
for i in params['data']['components']:
    m = np.ones_like(lam)
    for j in mask[i]:
        m[j - lam_limits[0]] = 0
    mask_dict[i] = m

ref_im = params['modelParams']['kwargs_fixed_full']['ref_image']
tpos = params['fittingParams']['init_tol_pos']

kwargs_likelihood = {'mask_dict':mask_dict,
                     'tol_positive': tpos}

fit_param_list = [('PSO', params['fittingParams']['kwargs_PSO']),
                  ('update_kwargs_likelihood', params['fittingParams']['kwargs_update_likelihood'])]

flux_ratios = []

for i in range(n_fits):
    print('iteration', i)
    kwargs_model, kwargs_fixed = construct_kwargs(i, kwargs_model_full, kwargs_fixed_full, kwargs_model_fit_indices, kwargs_fixed_fit_indices)
    qso_spec = MultiSpectrum(kwargs_data=kwargs_data, kwargs_model=kwargs_model, kwargs_fixed=kwargs_fixed)

    qso_spec.set_initial_values()

    for j in params['modelParams']['priors']:
        if i>= j["iteration"]:
            qso_spec.set_priors(j['feature'], j['prior'], j['images'])

    if i != 0:
        qso_spec.update_initial_values(kwargs_values_best)


    logL, kwargs_values = qso_spec.log_likelihood_from_kwargs(tol_positive=tpos)
    print(logL)
    try:
        simulated_flux = qso_spec.simulateSpectra(kwargs_values, plot=True, tol_positive=tpos)
        plt.savefig('initial_fit_'+str(i)+'.png', dpi=600)
    except TypeError:
        print("initial plot " + str(i) + ' failed')
    plt.close('all')


    fitting_seq = FittingSequence(fit_param_list, qso_spec, kwargs_likelihood)
    chain_seq = fitting_seq.run_sequence()
    pickle.dump(fitting_seq, open('fitseq_'+str(i)+'.pickle', 'wb'))
    fig, ax = fitting_seq.plot_convergence()
    fig.savefig('fit_'+str(i)+'_convergence.png', dpi=600)
    plt.close('all')
    kwargs_values_best = fitting_seq.get_kwargs_values_best(plot=True)
    plt.savefig('bestfit_'+str(i)+'_spectra.png', dpi=600)
    print("fit",i,"result")
    fr = qso_spec.get_flux_ratios_of_feature(kwargs_values_best, line, ref_image=ref_im)
    flux_ratios.append([fr[i] for i in fr.keys()])
    print(fr)


    #fitting sequence details
        #PSO after each model construction, update initial kwargs, repeat
        #set up priors etc if i == 0
    #make sure to save images, plots, etc after every round, print (maybe save to a file?) flux ratios
#do mcmc after all of that and make corner plot etc
plt.close('all')
flux_ratios = np.array(flux_ratios)
plt.plot(np.arange(n_fits), flux_ratios, '.-')
plt.savefig('flux_ratios.png')


fit_mcmc = [('update_kwargs_likelihood', {'tol_positive':params['fittingParams']['final_tol_pos']}),
            ('MCMC', params['fittingParams']['kwargs_MCMC'])]
fitting_seq = FittingSequence(fit_mcmc, qso_spec, kwargs_likelihood)
chain_seq = fitting_seq.run_sequence()
fig, ax = fitting_seq.plot_convergence()
fig.savefig('fit_final_convergence.png', dpi=600)
kwargs_values_best = fitting_seq.get_kwargs_values_best(plot=True)
plt.savefig('bestfit_final_spectra.png', dpi=600)

pickle.dump(fitting_seq, open('mcmc_chain.pickle', 'wb'))


mcmc_sampler = MCMCSampler(qso_spec, kwargs_likelihood=kwargs_likelihood)
mcmc_sampler.samples_mcmc = chain_seq[0][3]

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

rng = np.random.default_rng()
bigburn = params['plottingParams']['big_corner']['n_burn']
truths = None
if params['plottingParams']['big_corner']['plot_best_fit']:
    truths = qso_spec.param_handler.kwargs_nonlinear2array(chain_seq[0][2])

sampled = rng.choice(chain_seq[0][3][bigburn:], params['plottingParams']['big_corner']['n_samples'])
corner.corner(sampled, labels = mcmc_sampler.multi_spec.param_handler.free_nonlinear_param_list, truths = truths)
plt.savefig('big_corner.png')

print("Final Best Fit FRs:")
frdict = qso_spec.get_flux_ratios_of_feature(kwargs_values_best, line, ref_image=ref_im)
print(frdict)


if len(params['data']['components'])>1:
    fr = None
    if params['plottingParams']['FR_corner']['plot_best_fit']:
        fr = np.array([frdict[i] for i in frdict.keys()])

    narrow_doublet_fluxratios_post, fr_names = mcmc_sampler.flux_ratio_posterior(line,

                ref_image=ref_im, n_samples=params['plottingParams']['FR_corner']['n_samples'],
                n_burn_add=params['plottingParams']['FR_corner']['n_burn'])
    figure = corner.corner(narrow_doublet_fluxratios_post, labels=list(fr_names), truths = fr,
        quantiles=[0.16, 0.5, 0.84], show_titles=True, title_kwargs={"fontsize": 12})
    plt.savefig('flux_ratio_corner.png')

print('LogL',logL,"AIC",aic,"BIC",bic,"chi^2",chi2,"chi^2_v",red_chi2)


