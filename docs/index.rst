md_operator
===========

A neural operator that emulates molecular dynamics: it learns the family of
Markov propagators :math:`G_\tau : p(x_t) \to p(x_{t+\tau})` of an all-atom
system, as a conditional flow-matching model of the transition density, on top
of ESMFold2's pretrained all-atom diffusion denoiser.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   training_scheme
   scope_and_limits
   sampling_efficiency
   flow_ab_protocol
   parallel
   modules
   developer
   devcontainer
   vscode
   workflows


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
